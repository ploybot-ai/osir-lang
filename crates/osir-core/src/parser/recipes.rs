//! Reusable compile-time policies. Only closed, validated transformations
//! can affect the plan. No external code is executed while parsing a recipe.
use super::*;
use std::collections::BTreeMap;

enum Rule {
    Pattern,
    Share(Vec<String>),
    TiledAttention,
}

#[derive(Default)]
pub(super) struct Recipes {
    pub unary_graphs: BTreeMap<String, u64>,
    pub dispatch_graphs: BTreeMap<String, tensor::DispatchGraph>,
    pub(super) workloads: BTreeMap<String, Workload>,
    pub laws: BTreeMap<String, tensor::Law>,
    pub patterns: BTreeMap<String, tensor::VerifiedRule>,
    pub stages: BTreeMap<String, tensor::Stage>,
    pub operations: tensor::Operations,
    pub approximations: BTreeMap<String, tensor::VerifiedRule>,
    templates: BTreeMap<String, (Vec<String>, Vec<Token>)>,
    pub schedules: BTreeMap<String, Schedule>,
    pub specialized_csr: std::collections::BTreeSet<String>,
    pub streams: BTreeMap<String, stream::Stream>,
    pub layouts: BTreeMap<String, u64>,
    pub reductions: BTreeMap<String, Vec<String>>,
    rules: BTreeMap<String, Rule>,
}

fn resource_objective(id: &str) -> Option<ResourceObjective> {
    match id {
        "binary_size" => Some(ResourceObjective::BinarySize),
        "peak_memory" => Some(ResourceObjective::PeakMemory),
        "energy" => Some(ResourceObjective::Energy),
        _ => None,
    }
}

impl Parser {
    fn number_in(&mut self, max: u64) -> Result<u64, ParseError> {
        let n = self.expect_uint()?;
        if n == 0 || n > max {
            return Err(self.err(format!("expected a number in 1..={max}")));
        }
        Ok(n)
    }

    pub(super) fn graph_objective(&mut self, policy: &mut Schedule) -> Result<(), ParseError> {
        if self.cur().kind != TokKind::Comma {
            return Ok(());
        }
        self.bump();
        self.expect_kw("objective")?;
        self.expect(TokKind::LParen)?;
        match self.expect_ident()?.0.as_str() {
            "p95" => policy.optimize_p95 = true,
            "throughput" => policy.optimize_throughput = true,
            id => policy.resource = Some(resource_objective(id)
                .ok_or_else(|| self.err("expected p95, throughput, binary_size, peak_memory or energy"))?),
        }
        self.expect(TokKind::RParen)?;
        Ok(())
    }

    fn tile_dimensions(&mut self) -> Result<[u64; 3], ParseError> {
        let rows = self.number_in(128)?;
        self.expect(TokKind::Comma)?;
        let cols = self.number_in(256)?;
        self.expect(TokKind::Comma)?;
        let depth = self.number_in(512)?;
        if cols % 16 != 0 {
            return Err(self.err("tile columns must be a multiple of 16"));
        }
        Ok([rows, depth, cols / 16])
    }

    /// `auto`, `blocks`, o `DESDE, PESOS, ENTRADA, BLOQUE_P, BLOQUE_E [, bits(B)] [, split] [, ahead(V)] [, copy(l2|l1)] [, once]`, una vez por cada tramo de filas de entrada.
    fn mma(&mut self, policy: &mut Schedule) -> Result<(), ParseError> {
        for (palabra, politica) in [("auto", MmaPolicy::Auto), ("blocks", MmaPolicy::Blocks)] {
            if self.is_kw(palabra) {
                self.bump();
                if policy.mma.replace(politica).is_some() {
                    return Err(self.err(format!("mma({palabra}) excludes explicit shapes and other policies")));
                }
                return Ok(());
            }
        }
        let mut v = [0u32; 5];
        for (i, x) in v.iter_mut().enumerate() {
            if i > 0 {
                self.expect(TokKind::Comma)?;
            }
            *x = self.number_in(if i == 0 { u64::from(u32::MAX) } else { 256 })? as u32;
        }
        let mut shape = MmaShape { from: v[0], weights: v[1], inputs: v[2], block: [v[3], v[4]], bits: 0, split: false, ahead: 0, copy: MmaCopy::No, once: false };
        while self.cur().kind == TokKind::Comma {
            self.bump();
            match self.expect_ident()?.0.as_str() {
                "bits" if shape.bits == 0 => {
                    self.expect(TokKind::LParen)?;
                    shape.bits = self.number_in(16)? as u32;
                    self.expect(TokKind::RParen)?;
                }
                "split" if !shape.split => shape.split = true,
                "once" if !shape.once => shape.once = true,
                "ahead" if shape.ahead == 0 => {
                    self.expect(TokKind::LParen)?;
                    shape.ahead = self.number_in(8)? as u32;
                    self.expect(TokKind::RParen)?;
                }
                "copy" if shape.copy == MmaCopy::No => {
                    self.expect(TokKind::LParen)?;
                    shape.copy = match self.expect_ident()?.0.as_str() {
                        "l2" => MmaCopy::L2,
                        "l1" => MmaCopy::L1,
                        _ => return Err(self.err("expected l2 or l1")),
                    };
                    self.expect(TokKind::RParen)?;
                }
                _ => return Err(self.err("expected bits(4|8|16), split, ahead(1..=8), copy(l2|l1) or once")),
            }
        }
        if !shape.legal() {
            return Err(self.err("mma needs 16..=256 weight rows (by 16), 8..=128 input rows (by 8), up to 32 warps per block and 4, 8 or 16 bits"));
        }
        let shapes = match policy.mma.get_or_insert_with(|| MmaPolicy::Shapes(Vec::new())) {
            MmaPolicy::Auto | MmaPolicy::Blocks => return Err(self.err("mma(auto) and mma(blocks) exclude explicit shapes")),
            MmaPolicy::Shapes(s) => s,
        };
        if !shape.follows(shapes.last()) || shapes.len() == 8 {
            return Err(self.err("mma shapes start at 1 row and go up, at most 8; one with `once` may follow another from the same row"));
        }
        shapes.push(shape);
        Ok(())
    }

    fn sample_number(&mut self) -> Result<f64, ParseError> {
        if matches!(self.cur().kind, TokKind::UInt(_)) {
            Ok(self.expect_uint()? as f64)
        } else {
            self.expect_float()
        }
    }

    pub(super) fn workload_decl(&mut self) -> Result<(), ParseError> {
        self.expect_kw("workload")?;
        let name = self.expect_ident()?.0;
        self.expect(TokKind::LBrace)?;
        let mut work = Workload::default();
        let mut seen = std::collections::HashSet::new();
        while self.cur().kind != TokKind::RBrace {
            if self.is_kw("rows") && work.rows.is_empty() {
                work.rows = self.graph_rows()?;
                continue;
            }
            let key = self.expect_ident()?.0;
            if !seen.insert(key.clone()) {
                return Err(self.err("duplicate workload field"));
            }
            self.expect(TokKind::LParen)?;
            if key == "prefix_rows" {
                work.prefix_rows = self.number_in(1048576)? as u32;
            } else if key == "suffix_rows" {
                work.suffix_rows = self.number_in(1048576)? as u32;
            } else if key == "cycle" {
                work.cycle = Some(self.number_in(15)? as u32);
            } else if key == "sparse_rows" {
                loop {
                    let count = self.expect_uint()?;
                    if work.sparse_rows.len() >= 64 || count > u32::MAX as u64 {
                        return Err(self.err("expected up to 64 CSR row lengths in u32"));
                    }
                    work.sparse_rows.push(count as u32);
                    if self.cur().kind != TokKind::Comma {
                        break;
                    }
                    self.bump();
                }
            } else if key == "column_stride" {
                work.column_stride = Some(self.number_in(u32::MAX as u64)? as u32);
            } else if key == "input" {
                self.expect_kw("x")?;
                self.expect(TokKind::Comma)?;
                self.expect_kw("uniform")?;
                self.expect(TokKind::LParen)?;
                let lo = self.sample_number()? as f32;
                self.expect(TokKind::Comma)?;
                let hi = self.sample_number()? as f32;
                if !(lo < hi && (hi - lo).is_finite()) {
                    return Err(self.err("invalid uniform range"));
                }
                work.range = Some((lo, hi));
                self.expect(TokKind::RParen)?;
            } else {
                let v = self.sample_number()?;
                if !(0.0..=1.0).contains(&v) {
                    return Err(self.err("expected fraction in 0..1"));
                }
                match key.as_str() {
                    "selection" if v > 0.0 => work.selection = Some(v),
                    "repetition" => work.repetition = v,
                    "changed_rows" => work.changed_rows = Some(v),
                    _ => {
                        return Err(
                            self.err("expected selection, repetition, prefix_rows, suffix_rows, cycle, sparse_rows, column_stride or changed_rows")
                        );
                    }
                }
            }
            self.expect(TokKind::RParen)?;
        }
        self.bump();
        if work.prefix_rows > 0 && (work.rows.len() < 2 || work.rows.iter().any(|&r| r < work.prefix_rows)) {
            return Err(self.err("prefix_rows requires at least two calls containing the whole prefix"));
        }
        if work.suffix_rows > 0 && (work.rows.len() < 2 ||
            work.rows.iter().any(|&r| r < work.prefix_rows + work.suffix_rows)) {
            return Err(self.err("suffix_rows requires two calls and disjoint prefix and suffix"));
        }
        if let Some(period) = work.cycle {
            let p = period as usize;
            if p >= work.rows.len() || work.rows[p..] != work.rows[..work.rows.len()-p]
                || work.prefix_rows + work.suffix_rows > 0 || seen.contains("repetition")
                || work.changed_rows.is_some()
            {
                return Err(self.err("cycle requires repeating call sizes and no other repetition policy"));
            }
        }
        if work.rows.is_empty() || self.recipes.workloads.insert(name, work).is_some() {
            return Err(self.err("workload requires rows and a unique name"));
        }
        Ok(())
    }

    pub(super) fn sample_spec(&mut self, policy: &mut Schedule) -> Result<(), ParseError> {
        if self.is_kw("workload") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let id = self.expect_ident()?.0;
            self.expect(TokKind::RParen)?;
            let w = self
                .recipes
                .workloads
                .get(&id)
                .ok_or_else(|| self.err("unknown workload"))?;
            policy.sample_rows = w.rows.clone();
            policy.workload = Some(w.clone());
        } else {
            policy.sample_rows = self.graph_rows()?;
        }
        Ok(())
    }

    fn graph_rows(&mut self) -> Result<Vec<u32>, ParseError> {
        self.expect_kw("rows")?;
        self.expect(TokKind::LParen)?;
        let mut rows = vec![self.number_in(1048576)? as u32];
        while self.cur().kind == TokKind::Comma {
            if rows.len() == 16 {
                return Err(self.err("expected up to 16 sample sizes"));
            }
            self.bump();
            rows.push(self.number_in(1048576)? as u32);
        }
        self.expect(TokKind::RParen)?;
        Ok(rows)
    }

    fn worker_affinity(&mut self) -> Result<CpuAffinity, ParseError> {
        match self.expect_ident()?.0.as_str() {
            "system" => Ok(CpuAffinity::System),
            "l3" => Ok(CpuAffinity::L3),
            "spread" => Ok(CpuAffinity::Spread),
            _ => Err(self.err("expected system, l3 or spread")),
        }
    }

    fn tuning_space(&mut self, policy: &mut Schedule) -> Result<(), ParseError> {
        let named = matches!(self.cur().kind, TokKind::Ident(_));
        loop {
            let axis = if named {
                let key = self.expect_ident()?.0;
                self.expect(TokKind::LParen)?;
                key
            } else {
                "widths".into()
            };
            if axis == "affinity" {
                if !policy.affinity_choices.is_empty() {
                    return Err(self.err("duplicate tuning axis"));
                }
                loop {
                    let value = self.worker_affinity()?;
                    if policy.affinity_choices.contains(&value) {
                        return Err(self.err("duplicate affinity policy"));
                    }
                    policy.affinity_choices.push(value);
                    if self.cur().kind != TokKind::Comma {
                        break;
                    }
                    self.bump();
                }
                self.expect(TokKind::RParen)?;
                if self.cur().kind != TokKind::Comma {
                    break;
                }
                self.bump();
                continue;
            }
            let list = match axis.as_str() {
                "widths" => &mut policy.widths,
                "threads" => &mut policy.thread_choices,
                "interleave" => &mut policy.interleave,
                "parts" => &mut policy.parts,
                _ => return Err(self.err("expected widths, threads, interleave, affinity or parts")),
            };
            if !list.is_empty() {
                return Err(self.err("duplicate tuning axis"));
            }
            loop {
                let value = if axis == "interleave" {
                    let k = self.expect_uint()?;
                    if !matches!(k, 0 | 1 | 2 | 4 | 8) {
                        return Err(self.err("expected interleave 0,1,2,4,8"));
                    }
                    k
                } else if axis == "widths" {
                    let w = self.expect_uint()?;
                    if !matches!(w, 0 | 1 | 4 | 8) {
                        return Err(self.err("expected SIMD width 0,1,4,8"));
                    }
                    w
                } else {
                    self.number_in(64)?
                };
                if list.contains(&(value as u32)) {
                    return Err(self.err("duplicate tuning value"));
                }
                list.push(value as u32);
                if self.cur().kind != TokKind::Comma {
                    break;
                }
                self.bump();
            }
            if !named {
                break;
            }
            self.expect(TokKind::RParen)?;
            if self.cur().kind != TokKind::Comma {
                break;
            }
            self.bump();
        }

        Ok(())
    }

    fn processor(&mut self) -> Result<crate::egraph::Processor, ParseError> {
        use crate::egraph::Processor;
        self.expect(TokKind::LParen)?;
        let cpu = match self.expect_ident()?.0.as_str() {
            "scalar" => Processor::Scalar,
            "apple_m4" => Processor::AppleM4,
            "avx2" => Processor::Avx2,
            _ => return Err(self.err("expected scalar, apple_m4 or avx2")),
        };
        self.expect(TokKind::RParen)?;
        Ok(cpu)
    }

    // Strategies use the same validated alternatives and profiling machinery as
    // graph autotuning. Never schedule an unverified expression.
    pub(super) fn strategy_decl(&mut self) -> Result<(), ParseError> {
        self.expect_kw("strategy")?;
        let name = self.expect_ident()?.0;
        if self.recipes.streams.contains_key(&name) {
            return Err(self.err("duplicate strategy or schedule"));
        }
        let mut policy = Schedule {
            strategy: Some(name.clone()),
            ..Schedule::default()
        };
        let mut seen = std::collections::HashSet::new();
        let mut alternatives = vec![];
        let mut timed = false;
        let mut approximate = false;
        self.expect(TokKind::LBrace)?;
        while self.cur().kind != TokKind::RBrace {
            if self.is_kw("workload") && policy.workload.is_none() {
                self.sample_spec(&mut policy)?;
                continue;
            }
            let key = self.expect_ident()?.0;
            if !seen.insert(key.clone()) {
                return Err(self.err("duplicate strategy option"));
            }
            self.expect(TokKind::LParen)?;
            match key.as_str() {
                "saturate" | "egraph" | "explore" => loop {
                    let id = self.expect_ident()?.0;
                    let list = if key != "explore" {
                        if !self.recipes.patterns.contains_key(&id) {
                            return Err(self.err(format!("{key} expects a verified equation")));
                        }
                        &mut policy.saturation
                    } else {
                        let p = self
                            .recipes
                            .schedules
                            .get(&id)
                            .ok_or_else(|| self.err("unknown exploration policy"))?;
                        if !p.algorithms.is_empty()
                            || p.reuse_device
                            || p.storage != BlockStorage::default()
                            || p.sparse_width.is_some()
                            || p.strategy.is_some()
                            || p.egraph_cpu.is_some()
                            || p.cache_limit.is_some()
                            || p.reuse_prepared
                            || p.tiled_attention
                            || !p.shapes.is_empty()
                            || !p.gemm_shapes.is_empty()
                            || !p.widths.is_empty()
                        {
                            return Err(self.err("explore requires static graph schedules"));
                        }
                        approximate |= !p.substitutions.is_empty();
                        &mut alternatives
                    };
                    if list.len() >= 8 || list.contains(&id) {
                        return Err(self.err("expected up to eight distinct choices"));
                    }
                    list.push(id);
                    if self.cur().kind != TokKind::Comma {
                        break;
                    }
                    self.bump();
                },
                "budget" => {
                    let ms = self.number_in(60000)?;
                    self.expect(TokKind::Comma)?;
                    policy.saturation_budget = Some((ms, self.number_in(67108864)?));
                }
                "cost" => match self.expect_ident()?.0.as_str() {
                    "cpu" => policy.egraph_cpu = Some(self.processor()?),
                    "peak" => policy.peak_first = true,
                    "operations" => (),
                    "median" => timed = true,
                    "throughput" => {
                        timed = true;
                        policy.optimize_throughput = true;
                    }
                    "p95" => {
                        timed = true;
                        policy.optimize_p95 = true;
                    }
                    id => {
                        policy.resource = Some(resource_objective(id)
                            .ok_or_else(|| self.err("unknown strategy objective"))?);
                        timed = true;
                    }
                },
                "verify" if self.is_kw("exact") => {
                    self.bump();
                }
                "verify" => loop {
                    let id = self.expect_ident()?.0;
                    let metric = Metric::ALL
                        .iter()
                        .find(|(_, name)| *name == id)
                        .ok_or_else(|| self.err("expected exact, max_error, relative, worst_row or argmax"))?
                        .0;
                    self.expect(TokKind::LParen)?;
                    let limit = self.sample_number()?;
                    self.expect(TokKind::RParen)?;
                    if !limit.is_finite() || limit < 0.0 || policy.quality.iter().any(|(m, _)| *m == metric) {
                        return Err(self.err("expected distinct metrics with a finite limit"));
                    }
                    policy.quality.push((metric, limit));
                    if self.cur().kind != TokKind::Comma {
                        break;
                    }
                    self.bump();
                },
                _ => return Err(self.err("unknown strategy option")),
            }
            self.expect(TokKind::RParen)?;
        }
        self.bump();
        if seen.contains("egraph") != policy.egraph_cpu.is_some()
            || (seen.contains("egraph") && seen.contains("saturate"))
        {
            return Err(self.err("use egraph with cost(cpu(...)) and without saturate"));
        }
        if policy.saturation.is_empty() && alternatives.is_empty() {
            return Err(self.err("expected saturate or explore"));
        }
        if timed != policy.workload.is_some() || (!timed && !alternatives.is_empty()) {
            return Err(self.err("explore requires workload and a measured cost"));
        }
        if policy.saturation_budget.is_some() && !seen.contains("saturate") {
            return Err(self.err("budget requires saturate"));
        }
        if approximate && policy.quality.is_empty() {
            return Err(self.err("approximate alternatives require verify(METRIC(limit))"));
        }
        if approximate && policy.resource.is_some() {
            return Err(self.err("approximate alternatives require a timed cost"));
        }
        if approximate && alternatives.iter().any(|id| self.recipes.schedules[id].gpu_share.is_some()) {
            return Err(self.err("approximate alternatives cannot share the device"));
        }
        if !approximate && !policy.quality.is_empty() {
            return Err(self.err("a quality limit requires an approximate alternative"));
        }
        if timed && policy.saturation_budget.is_some() {
            // Reserve identifiers in deterministic breadth-first order. Graph
            // parsing removes every ordinal the bounded search did not visit.
            policy.search_state = Some(0);
            let mut options = vec![("plain".to_owned(), Schedule::default())];
            for alt in alternatives {
                options.push((alt.clone(), self.recipes.schedules[&alt].clone()));
            }
            'states: for index in 0..=32 {
                for (j, (label, schedule)) in options.iter().enumerate() {
                    if index == 0 && j == 0 { continue; }
                    if policy.algorithms.len() == 31 { break 'states; }
                    let mut candidate = schedule.clone();
                    candidate.saturation = policy.saturation.clone();
                    candidate.saturation_budget = policy.saturation_budget;
                    candidate.search_state = Some(index);
                    candidate.strategy = Some(name.clone());
                    candidate.quality = policy.quality.clone();
                    let id = format!("{name}:{index}:{j}:{label}");
                    self.recipes.schedules.insert(id.clone(), candidate);
                    policy.algorithms.push(id);
                }
            }
        } else if timed {
            // The unmodified module is candidate zero and the fallback.
            let rules = std::mem::take(&mut policy.saturation);
            if !rules.is_empty() {
                let id = format!("{name}:saturated");
                self.recipes.schedules.insert(
                    id.clone(),
                    Schedule {
                        saturation: rules.clone(),
                        strategy: Some(name.clone()),
                        ..Schedule::default()
                    },
                );
                policy.algorithms.push(id);
            }
            for alt in alternatives {
                let mut candidate = self.recipes.schedules[&alt].clone();
                candidate.saturation = rules.clone();
                candidate.strategy = Some(name.clone());
                candidate.quality = policy.quality.clone();
                let id = format!("{name}:{alt}");
                self.recipes.schedules.insert(id.clone(), candidate);
                policy.algorithms.push(id);
            }
        }
        if self.recipes.schedules.insert(name, policy).is_some() {
            return Err(self.err("duplicate strategy or schedule"));
        }
        Ok(())
    }

    pub(super) fn schedule_decl(&mut self) -> Result<(), ParseError> {
        self.expect_kw("schedule")?;
        let name = self.expect_ident()?.0;
        self.expect(TokKind::LBrace)?;
        if self.recipes.streams.contains_key(&name) {
            return Err(self.err("duplicate schedule"));
        }
        if self.is_kw("stream") || self.is_kw("double_buffer") || self.is_kw("pipeline") {
            return self.stream_schedule(name);
        }
        let mut policy = Schedule::default();
        let mut seen = std::collections::HashSet::new();
        while self.cur().kind != TokKind::RBrace {
            let key = self.expect_ident()?.0;
            let option = match self.peek_kind(1) {
                _ if key == "delta" => "row cache".into(),
                TokKind::Ident(s) if key == "reuse" && matches!(s.as_str(), "workspace" | "workspaces") => "reuse(buffers)".into(),
                TokKind::Ident(s)
                    if key == "reuse"
                        && matches!(s.as_str(), "buffers" | "scalars" | "inplace" | "device" | "dependencies") =>
                {
                    format!("reuse({s})")
                }
                TokKind::Ident(s)
                    if key == "reuse"
                        && matches!(s.as_str(), "partial" | "prefix" | "memo" | "incremental") =>
                {
                    "row cache".into()
                }
                _ => key.clone(),
            };
            if !matches!(key.as_str(), "for_shape" | "substitute" | "mma") && !seen.insert(option) {
                return Err(self.err(format!("duplicate schedule option {key}")));
            }
            self.expect(TokKind::LParen)?;
            match key.as_str() {
                "substitute" => {
                    let next = self.substitution()?;
                    if policy.substitutions.iter().any(|s| s.rule == next.rule) {
                        return Err(self.err("duplicate substitution"));
                    }
                    policy.substitutions.push(next);
                }
                "egraph" => {
                    self.expect_kw("wrap")?;
                    self.expect(TokKind::Comma)?;
                    self.expect_kw("cpu")?;
                    policy.egraph_cpu = Some(self.processor()?);
                }
                "layout" | "compress" => {
                    self.expect_kw("auto")?;
                    if key == "layout" {
                        policy.storage.layout = true;
                    } else {
                        policy.storage.compress = true;
                    }
                }
                "reuse" if self.is_kw("device") => {
                    self.bump();
                    if self.cur().kind == TokKind::Comma {
                        self.bump();
                        policy.device_bytes = Some(self.number_in(64 * 1024 * 1024)?);
                    } else {
                        policy.reuse_device = true;
                    }
                }
                "specialize" => {
                    self.expect_kw("sparse")?;
                    self.expect(TokKind::Comma)?;
                    policy.sparse_width = Some(self.number_in(u32::MAX as u64)? as u32);
                }
                "affinity" => policy.affinity = self.worker_affinity()?,
                // Con 0, solo la CPU: sus bucles ni preguntan por el dispositivo.
                "device_share" => {
                    let n = self.expect_uint()?;
                    if n > 100 {
                        return Err(self.err("expected a number in 0..=100"));
                    }
                    policy.gpu_share = Some(n as u32);
                }
                "mma" => self.mma(&mut policy)?,
                "partition" => policy.ranges.partition = self.number_in(64)? as u32,
                "group" => policy.ranges.group = self.number_in(u32::MAX as u64)? as u32,
                "batch" => policy.ranges.batch = self.number_in(u32::MAX as u64)? as u32,
                "hoist" | "sink" | "rematerialize" => {
                    self.expect_kw("scalars")?;
                    match key.as_str() {
                        "hoist" => policy.motion.hoist = true,
                        "sink" => policy.motion.sink = true,
                        _ => policy.motion.rematerialize = true,
                    }
                }
                "prefetch" => {
                    let slice = self.expect_ident()?.0;
                    self.expect(TokKind::Comma)?;
                    policy.prefetch = Some((slice, self.number_in(u32::MAX as u64)? as u32));
                }
                "delta" => {
                    let mode = match self.expect_ident()?.0.as_str() {
                        "rows" => RowCache::Partial,
                        "append" => RowCache::Prefix,
                        "edits" => RowCache::Incremental,
                        _ => return Err(self.err("expected rows, append or edits")),
                    };
                    self.expect(TokKind::Comma)?;
                    policy.row_cache = Some((mode, self.number_in(65536)?, 0));
                }
                "tile" => policy.block = self.tile_dimensions()?,
                "interleave" => {
                    self.expect_kw("softmax")?;
                    self.expect(TokKind::Comma)?;
                    let lanes = self.number_in(8)? as u32;
                    if !matches!(lanes, 2 | 4 | 8) {
                        return Err(self.err("expected softmax interleave 2, 4 or 8"));
                    }
                    policy.softmax_interleave = lanes;
                }
                "materialize" => {
                    policy.full = match self.expect_ident()?.0.as_str() {
                        "full" => true,
                        "tile" => false,
                        _ => return Err(self.err("expected full or tile")),
                    }
                }
                "rewrite" => loop {
                    let rule = self.expect_ident()?.0;
                    match self.recipes.rules.get(&rule) {
                        Some(Rule::Pattern) => policy.graph_rules.push(rule),
                        Some(Rule::TiledAttention) => policy.tiled_attention = true,
                        Some(Rule::Share(ops)) => {
                            for op in ops {
                                if !policy.shared_ops.contains(op) {
                                    policy.shared_ops.push(op.clone());
                                }
                            }
                        }
                        None => return Err(self.err("unknown rewrite")),
                    }
                    if self.cur().kind != TokKind::Comma {
                        break;
                    }
                    self.bump();
                },
                "reuse" if self.is_kw("auto") => {
                    self.bump();
                    self.expect(TokKind::Comma)?;
                    self.sample_spec(&mut policy)?;
                    let mut limit = 4 * 1024 * 1024;
                    if self.cur().kind == TokKind::Comma
                        && matches!(self.peek_kind(1),TokKind::Ident(id) if id=="bytes")
                    {
                        self.bump();
                        self.expect_kw("bytes")?;
                        self.expect(TokKind::LParen)?;
                        limit = self.number_in(64 * 1024 * 1024)?;
                        self.expect(TokKind::RParen)?;
                    }
                    self.graph_objective(&mut policy)?;
                    // Internal keys use punctuation unavailable in identifiers.
                    for (label, scalars, buffers, cap, inplace, workspace) in [
                        ("common", false, false, None, false, false),
                        ("scalars", true, false, None, false, false),
                        ("local", false, true, None, false, false),
                        ("retained", false, true, Some(limit), false, false),
                        ("combined", true, true, Some(limit), false, false),
                        ("inplace", false, true, None, true, false),
                        ("workspace", false, true, Some(limit), false, true),
                        ("compact", true, true, Some(limit), true, true),
                    ] {
                        let id = format!("{name}:{label}");
                        self.recipes.schedules.insert(
                            id.clone(),
                            Schedule {
                                reuse: true,
                                reuse_scalars: scalars,
                                reuse_buffers: buffers,
                                scratch_limit: cap,
                                reuse_inplace: inplace,
                                workspace,
                                ..Schedule::default()
                            },
                        );
                        policy.algorithms.push(id);
                    }
                    // Sharing can lengthen live ranges across fusion boundaries.
                    // Measure fusion alone too when a workload is supplied.
                    if policy.workload.is_some() {
                        for inplace in [false, true] {
                            let id = format!("{name}:fuse-{inplace}");
                            self.recipes.schedules.insert(
                                id.clone(),
                                Schedule {
                                    reuse_scalars: true,
                                    reuse_buffers: inplace,
                                    reuse_inplace: inplace,
                                    ..Schedule::default()
                                },
                            );
                            policy.algorithms.push(id);
                        }
                    }
                }
                "reuse" if self.is_kw("scalars") => {
                    self.bump();
                    policy.reuse_scalars = true;
                }
                "reuse" if self.is_kw("inplace") => {
                    self.bump();
                    policy.reuse_buffers = true;
                    policy.reuse_inplace = true;
                }
                "reuse" if self.is_kw("buffers") || self.is_kw("workspace") || self.is_kw("workspaces") => {
                    policy.workspaces = self.is_kw("workspaces");
                    policy.workspace = self.is_kw("workspace") || policy.workspaces;
                    if policy.workspace {
                        policy.scratch_limit = Some(4 * 1024 * 1024);
                    }
                    self.bump();
                    policy.reuse_buffers = true;
                    if self.cur().kind == TokKind::Comma {
                        self.bump();
                        policy.scratch_limit = Some(self.number_in(64 * 1024 * 1024)?);
                    }
                }
                "reuse"
                    if self.is_kw("partial")
                        || self.is_kw("prefix")
                        || self.is_kw("memo")
                        || self.is_kw("incremental") =>
                {
                    let mode = if self.is_kw("partial") {
                        RowCache::Partial
                    } else if self.is_kw("prefix") {
                        RowCache::Prefix
                    } else if self.is_kw("incremental") {
                        RowCache::Incremental
                    } else {
                        RowCache::Memo
                    };
                    self.bump();
                    self.expect(TokKind::Comma)?;
                    policy.row_cache = Some((mode, self.number_in(65536)?, 0));
                    if self.cur().kind == TokKind::Comma {
                        self.bump();
                        policy.row_parameter_limit = Some(self.number_in(65536)?);
                    }
                }
                "reuse" if self.is_kw("dependencies") => {
                    self.bump();
                    self.expect(TokKind::Comma)?;
                    policy.dependency_bytes = Some(self.number_in(4 * 1024 * 1024)?);
                }
                "reuse" if self.is_kw("compressed") => {
                    self.bump();
                    policy.storage.compressed_bytes = if self.cur().kind == TokKind::Comma {
                        self.bump();
                        let bytes = self.number_in(64 * 1024 * 1024)? as u32;
                        if self.cur().kind == TokKind::Comma {
                            self.bump();
                            self.expect_kw("with_input")?;
                            policy.storage.compressed_with_input = true;
                        }
                        bytes
                    } else {
                        4 * 1024 * 1024
                    };
                }
                "reuse" if self.is_kw("prepared") || self.is_kw("invariant") || self.is_kw("tiles") => {
                    policy.reuse_tiles = self.is_kw("tiles");
                    self.bump();
                    policy.reuse_prepared = true;
                }
                "reuse" if self.is_kw("last") => {
                    self.bump();
                    self.expect(TokKind::Comma)?;
                    policy.cache_limit = Some(self.number_in(65536)?);
                }
                "reuse" => {
                    self.expect_kw("common")?;
                    policy.reuse = true;
                }
                "autotune" if self.is_kw("affinity") && self.peek_kind(1) == &TokKind::Comma => {
                    self.bump();
                    self.bump();
                    self.sample_spec(&mut policy)?;
                    self.graph_objective(&mut policy)?;
                    for affinity in [CpuAffinity::L3, CpuAffinity::Spread] {
                        let id = format!("{name}:{}", affinity.name());
                        self.recipes.schedules.insert(id.clone(), Schedule {
                            affinity,
                            ..Schedule::default()
                        });
                        policy.algorithms.push(id);
                    }
                }
                "autotune" if self.is_kw("algorithms") => {
                    self.bump();
                    self.expect(TokKind::LParen)?;
                    loop {
                        let id = self.expect_ident()?.0;
                        let candidate = self
                            .recipes
                            .schedules
                            .get(&id)
                            .ok_or_else(|| self.err("unknown alternative schedule"))?;
                        if candidate.reuse_device || candidate.storage != BlockStorage::default()
                            || candidate.egraph_cpu.is_some()
                            || !candidate.algorithms.is_empty()
                            || !candidate.widths.is_empty()
                            || !candidate.shapes.is_empty()
                            || !candidate.gemm_shapes.is_empty()
                            || candidate.cache_limit.is_some()
                            || !candidate.substitutions.is_empty()
                            || (!candidate.tiled_attention && candidate.block != Schedule::default().block)
                        {
                            return Err(self.err("expected a non-recursive row schedule"));
                        }
                        if policy.algorithms.len() >= 8 || policy.algorithms.contains(&id) {
                            return Err(self.err("expected up to eight distinct alternatives"));
                        }
                        policy.algorithms.push(id);
                        if self.cur().kind != TokKind::Comma {
                            break;
                        }
                        self.bump();
                    }
                    self.expect(TokKind::RParen)?;
                    self.expect(TokKind::Comma)?;
                    self.sample_spec(&mut policy)?;
                    self.graph_objective(&mut policy)?;
                }
                "autotune" => {
                    self.tuning_space(&mut policy)?;
                    if policy.widths.is_empty() {
                        policy.widths = vec![0, 1, 4, 8];
                    }
                }
                "for_shape" => {
                    let dim = self.number_in(u32::MAX as u64)? as u32;
                    self.expect(TokKind::Comma)?;
                    let rows = self.number_in(u32::MAX as u64)? as u32;
                    self.expect(TokKind::Comma)?;
                    if self.is_kw("tile") {
                        self.bump();
                        self.expect(TokKind::LParen)?;
                        let tile = self.tile_dimensions()?;
                        self.expect(TokKind::RParen)?;
                        if policy.gemm_shapes.len() >= 8
                            || policy.gemm_shapes.insert((dim, rows), tile).is_some()
                        {
                            return Err(self.err("expected up to eight distinct GEMM shapes (K,N)"));
                        }
                        self.expect(TokKind::RParen)?;
                        continue;
                    }
                    let mut local = Schedule::default();
                    self.tuning_space(&mut local)?;
                    if local.thread_choices.len() != 1
                        || local.affinity_choices.len() > 1
                        || local.parts.len() > 1
                        || local.interleave.len() > 1
                        || local.widths.len() > 1
                    {
                        return Err(
                            self.err("for_shape requires threads(T) and one value per axis")
                        );
                    }
                    let shape = ShapeSchedule {
                        affinity: local.affinity_choices.first().copied(),
                        threads: local.thread_choices[0],
                        parts: local.parts.first().copied().unwrap_or(0),
                        width: local.widths.first().copied().unwrap_or(0),
                        interleave: local.interleave.first().copied().unwrap_or(0),
                    };
                    if shape.threads * shape.parts > 64 || (shape.threads == 1 && shape.parts != 0)
                    {
                        return Err(self.err("invalid for_shape partitions"));
                    }
                    if policy.shapes.len() >= 64
                        || policy.shapes.insert((dim, rows), shape).is_some()
                    {
                        return Err(self.err("expected at most 64 distinct for_shape cases"));
                    }
                }
                "parallel" => policy.threads = Some(self.number_in(64)? as u32),
                _ => return Err(self.err(format!("unknown schedule option {key}"))),
            }
            self.expect(TokKind::RParen)?;
        }
        self.bump();
        if seen.contains("affinity") && !policy.affinity_choices.is_empty() {
            return Err(self.err("choose either fixed or calibrated affinity"));
        }
        if !policy.gemm_shapes.is_empty() && (!policy.shapes.is_empty()
            || !policy.widths.is_empty() || !policy.algorithms.is_empty() || policy.tiled_attention)
        {
            return Err(self.err("GEMM shape tiles require a static schedule without row variants or tiled_attention"));
        }
        if !policy.algorithms.is_empty() && (seen.len() != 1 || !policy.shapes.is_empty()) {
            return Err(self.err("put policy options inside the alternative schedules"));
        }
        if policy.reuse_device && seen.len() != 1 {
            return Err(self.err("reuse(device) requires a standalone schedule"));
        }
        if policy.row_cache.is_some() && policy.cache_limit.is_some() {
            return Err(self.err("conflicting caches"));
        }
        if policy.reuse_scalars && policy.full {
            return Err(self.err("reuse(scalars) conflicts with materialize(full)"));
        }
        if policy.softmax_interleave != 0 && (!policy.tiled_attention || policy.block[0] != 32) {
            return Err(self.err("interleave(softmax,N) requires tiled_attention with tile(32,32,K)"));
        }
        if policy.tiled_attention && (policy.full || !matches!(policy.block, [32, _, 2] | [6, _, 1]))
        {
            return Err(self.err("tiled_attention requires tile(32,32,K) or tile(6,16,K) with materialize(tile)"));
        }
        if self.recipes.schedules.insert(name, policy).is_some() {
            return Err(self.err("duplicate schedule"));
        }
        Ok(())
    }

    pub(super) fn recipe_decl(&mut self) -> Result<(), ParseError> {
        let (kind, span) = self.expect_ident()?;
        let name = self.expect_ident()?.0;
        self.expect(TokKind::Eq)?;
        match kind.as_str() {
            "law" => return self.law_decl(name),
            "rewrite" => return self.rewrite_decl(name),
            "layout" => {
                self.expect_kw("panels")?;
                self.expect(TokKind::LParen)?;
                let width = self.number_in(u32::MAX as u64)?;
                if !width.is_power_of_two() || self.recipes.layouts.insert(name, width).is_some() {
                    return Err(self.err("layout must be unique with a power-of-two width"));
                }
            }
            "reduce_state" if self.is_kw("blocks") => {
                self.block_reduction(&name, span)?;
                if self
                    .module
                    .functions
                    .iter()
                    .filter(|f| f.name == name)
                    .count()
                    != 1
                {
                    return Err(self.err("duplicate reduction function"));
                }
                return Ok(());
            }
            "reduce_state" => {
                self.expect(TokKind::LParen)?;
                let mut fields = Vec::new();
                loop {
                    let field = self.expect_ident()?.0;
                    if !matches!(
                        field.as_str(),
                        "sum" | "squares" | "min" | "max" | "product"
                    ) || fields.contains(&field)
                    {
                        return Err(self.err("expected distinct sum, squares, min, max or product"));
                    }
                    fields.push(field);
                    if self.cur().kind != TokKind::Comma {
                        break;
                    }
                    self.bump();
                }
                if self.recipes.reductions.insert(name, fields).is_some() {
                    return Err(self.err("duplicate reduction"));
                }
            }
            _ => return Err(self.err("unknown recipe")),
        }
        self.expect(TokKind::RParen)?;
        Ok(())
    }
}

impl Parser {
    // Target-specific lowering and selective CSE are separate from graph equations.
    fn rewrite_decl(&mut self, name: String) -> Result<(), ParseError> {
        if self.is_kw("share") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let mut ops = Vec::new();
            loop {
                let op = self.expect_ident()?.0;
                if !shareable(&op) || ops.contains(&op) {
                    return Err(self.err("expected distinct parameter-free graph operations"));
                }
                ops.push(op);
                if self.cur().kind != TokKind::Comma {
                    break;
                }
                self.bump();
            }
            self.expect(TokKind::RParen)?;
            if self.recipes.rules.insert(name, Rule::Share(ops)).is_some() {
                return Err(self.err("duplicate rewrite"));
            }
            return Ok(());
        }
        if self.is_kw("relative_attention") {
            self.bump();
            self.expect(TokKind::Arrow)?;
            self.expect_kw("tiled_attention")?;
            if self
                .recipes
                .rules
                .insert(name, Rule::TiledAttention)
                .is_some()
            {
                return Err(self.err("duplicate rewrite"));
            }
            return Ok(());
        }
        let pattern = self.verified_rule()?;
        if self
            .recipes
            .rules
            .insert(name.clone(), Rule::Pattern)
            .is_some()
        {
            return Err(self.err("duplicate rewrite"));
        }
        self.recipes.patterns.insert(name, pattern);
        Ok(())
    }
}

impl Parser {
    // Templates are delimited token trees, never string substitutions. Only
    // integer arguments may be substituted, and expansion cannot recurse.
    pub(super) fn template_decl(&mut self) -> Result<(), ParseError> {
        self.expect_kw("template")?;
        let name = self.expect_ident()?.0;
        self.expect(TokKind::LParen)?;
        let mut args = vec![];
        loop {
            let arg = self.expect_ident()?.0;
            if args.contains(&arg) {
                return Err(self.err("duplicate template parameter"));
            }
            args.push(arg);
            if self.cur().kind != TokKind::Comma {
                break;
            }
            self.bump();
        }
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::LBrace)?;
        if !self.is_kw("fn") && !self.is_kw("tensor") && !self.is_kw("pipeline") {
            return Err(self.err("template requires a function, tensor or pipeline"));
        }
        let start = self.pos;
        self.bump();
        self.expect_kw("result")?;
        let mut depth = 1;
        loop {
            match self.cur().kind {
                TokKind::Eof => return Err(self.err("unclosed template")),
                TokKind::LBrace => depth += 1,
                TokKind::RBrace => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            self.bump();
        }
        let body = self.tokens[start..self.pos].to_vec();
        self.bump();
        if self.recipes.templates.insert(name, (args, body)).is_some() {
            return Err(self.err("duplicate template"));
        }
        Ok(())
    }

    pub(super) fn specialization(&mut self, layers: &mut tensor::Layers) -> Result<(), ParseError> {
        let span = self.expect_kw("specialize")?;
        let name = self.expect_ident()?.0;
        self.expect(TokKind::Eq)?;
        let id = self.expect_ident()?.0;
        let (args, mut body) = self
            .recipes
            .templates
            .get(&id)
            .cloned()
            .ok_or_else(|| self.err("unknown template"))?;
        self.expect(TokKind::LParen)?;
        for (i, arg) in args.iter().enumerate() {
            if i > 0 {
                self.expect(TokKind::Comma)?;
            }
            let n = if self.is_kw("autotune") { self.tuned_constant(&format!("{name}.{arg}"))? } else { self.expect_uint()? };
            for token in &mut body[2..] {
                if matches!(&token.kind, TokKind::Ident(s) if s == arg) {
                    token.kind = TokKind::UInt(n);
                }
            }
        }
        self.expect(TokKind::RParen)?;
        body[1].kind = TokKind::Ident(name);
        body.push(Token {
            kind: TokKind::Eof,
            span,
        });
        let saved = std::mem::replace(&mut self.tokens, body);
        let pos = std::mem::take(&mut self.pos);
        if self.is_kw("fn") {
            let f = self.parse_fn_decl()?;
            self.module.functions.push(f);
        } else {
            self.parse_tensor(layers)?;
        }
        self.expect(TokKind::Eof)?;
        self.tokens = saved;
        self.pos = pos;
        Ok(())
    }

    /// `autotune(a, b, ...)` como argumento de una plantilla: vale `a` salvo que un perfil
    /// elija otro de la lista.
    fn tuned_constant(&mut self, name: &str) -> Result<u64, ParseError> {
        self.expect_kw("autotune")?;
        self.expect(TokKind::LParen)?;
        let mut values = vec![self.expect_uint()?];
        while self.cur().kind == TokKind::Comma {
            self.bump();
            let n = self.expect_uint()?;
            if values.contains(&n) || values.len() == 16 {
                return Err(self.err("expected up to 16 distinct constants"));
            }
            values.push(n);
        }
        self.expect(TokKind::RParen)?;
        let chosen = match self.choices.remove(name) {
            None => values[0],
            Some(v) => v.parse().ok().filter(|n| values.contains(n))
                .ok_or_else(|| self.err(format!("{name}: the chosen constant is not in its autotune list")))?,
        };
        self.module.tuned_constants.push(TunedConstant { name: name.to_string(), values, chosen });
        Ok(chosen)
    }

    pub(super) fn bind_schedule(&mut self, name: &str) -> Result<(), ParseError> {
        self.expect_kw("using")?;
        let id = self.expect_ident()?.0;
        let mut policy = self
            .recipes
            .schedules
            .get(&id)
            .cloned()
            .ok_or_else(|| self.err("unknown schedule"))?;
        if policy.egraph_cpu.is_some() && policy.strategy.is_none() && self.module.find_function(name).is_none() {
            return Err(self.err("egraph(wrap,...) requires optimize on an existing function"));
        }
        if self.module.schedules.contains_key(name) {
            return Err(self.err("duplicate schedule binding"));
        }
        // Zero marks the CPU control of a device search. An unmarked
        // schedule keeps the existing adaptive runtime.
        if policy.algorithms.iter().any(|id| self.recipes.schedules.get(id).is_some_and(|s|s.gpu_share.is_some())) {
            if policy.gpu_share.is_some() || policy.resource.is_some() {
                return Err(self.err("device search requires a CPU control and a time objective"));
            }
            policy.gpu_share = Some(0);
        }
        if policy.reuse_device {
            let f = self.module.find_function(name)
                .ok_or_else(|| self.err("reuse(device) requires optimize on an existing function"))?;
            // Only direct, synchronous maps. No callees, subregions, atomic
            // arguments or unproved aliases may invalidate a borrowed input.
            for (p, ty) in &f.params {
                let TypeExpr::Slice { region, cap: CapMode::Shr, elem } = ty else { continue };
                if crate::param_codec(f,p).is_some() { continue; }
                let bytes = match elem.as_ref() {
                    TypeExpr::Int { width: IntWidth::W8, .. } => 1,
                    TypeExpr::Int { width: IntWidth::W16, .. } => 2,
                    TypeExpr::Int { width: IntWidth::W32, .. }
                    | TypeExpr::Float { width: FloatWidth::F32, .. } => 4,
                    TypeExpr::Int { width: IntWidth::W64, .. } => 8,
                    _ => continue,
                };
                if !f.params.iter().all(|(_,t)| match t {
                    TypeExpr::Slice { cap: CapMode::Shr, .. } => true,
                    TypeExpr::Slice { region: dst, cap: CapMode::Mut, .. } => {
                        dst != region && f.where_clauses.iter().any(|w| matches!(w,
                            WhereClause::Disjoint(a,b) if (a == region && b == dst) || (b == region && a == dst)))
                    }
                    TypeExpr::Slice { .. } | TypeExpr::EffectToken(_) => false,
                    _ => true,
                }) { continue; }
                let mut uses = 0;
                for &id in &self.module.region(f.body).nodes {
                    let NodeKind::ParMap { in_slice: Expr::Var(src), .. } = &self.module.node(id).kind else {
                        return Err(self.err("reuse(device) requires a sequence of direct par_map operations"));
                    };
                    uses += usize::from(src == p);
                }
                if uses >= 2 {
                    policy.device_inputs.push((p.clone(),bytes));
                }
            }
            if policy.device_inputs.is_empty() {
                return Err(self.err("reuse(device) needs a repeated shared input disjoint from every write"));
            }
            self.module.row_demand.push(format!(
                "{name}: reuse(device) scoped to synchronous build-lib --target=auto calls, inputs {:?}",
                policy.device_inputs
            ));
        }
        if let Some(selected) = self.choices.remove(name) {
            if !policy.algorithms.contains(&selected) {
                return Err(self.err("undeclared algorithm"));
            }
            let mut choice = self.recipes.schedules[&selected].clone();
            if policy.gpu_share == Some(0) && choice.gpu_share.is_none() {
                choice.gpu_share = Some(0);
            }
            choice.algorithms = policy.algorithms;
            choice.sample_rows = policy.sample_rows;
            choice.workload = policy.workload;
            choice.optimize_p95 = policy.optimize_p95;
            choice.quality = policy.quality;
            choice.optimize_throughput = policy.optimize_throughput;
            choice.resource = policy.resource;
            if let Some(percent) = choice.gpu_share {
                self.module.row_demand.push(format!("{name}: selected {selected}, device_share {percent}% on independent maps"));
            }
            self.module.schedules.insert(name.into(), choice);
            return Ok(());
        }
        if !policy.shapes.is_empty() {
            let f = self
                .module
                .find_function(name)
                .filter(|f| crate::row_kernel(&self.module, f).is_some())
                .ok_or_else(|| {
                    self.err("for_shape requires optimize on an eligible row function")
                })?;
            for hint in &self.module.region(f.body).hints {
                if let Hint::Strategy { rule, .. } = hint
                    && policy.shapes.contains_key(&(rule.dim, rule.rows))
                {
                    return Err(self.err("for_shape conflicts with hint.strategy"));
                }
            }
        }
        if let Some(percent) = policy.gpu_share {
            self.module.row_demand.push(format!("{name}: device_share {percent}% on independent maps"));
        }
        if let Some(bytes) = policy.device_bytes {
            self.module.row_demand.push(format!(
                "{name}: reuse(device,{bytes}) synchronous GPU maps, owned read-only snapshot or bypass"
            ));
        }
        self.module.schedules.insert(name.into(), policy);
        Ok(())
    }
}

pub(super) fn shareable(op: &str) -> bool {
    matches!(
        op,
        "relu"
            | "gelu"
            | "softmax"
            | "add"
            | "sub"
            | "mul"
            | "div"
            | "rem"
            | "pow"
            | "abs"
            | "neg"
            | "sqrt"
            | "floor"
            | "ceil"
            | "exp"
            | "log"
            | "fma"
            | "minimum"
            | "maximum"
            | "attention"
    )
}
