//! Definición en memoria de OSIR-Core en arenas contiguas.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

impl Default for Span {
    fn default() -> Self {
        Self { line: 1, col: 1 }
    }
}

/// Dónde está escrito algo, solo para los mensajes: dos regiones iguales escritas en sitios
/// distintos siguen siendo iguales.
#[derive(Debug, Clone, Copy, Default)]
pub struct WrittenAt(pub Span);

impl PartialEq for WrittenAt {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub u32);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CpuAffinity {
    #[default]
    System,
    L3,
    Spread,
}

impl CpuAffinity {
    pub fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::L3 => "l3",
            Self::Spread => "spread",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShapeSchedule {
    pub affinity: Option<CpuAffinity>,
    pub threads: u32,
    pub parts: u32,
    pub width: u32,
    pub interleave: u32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Workload {
    pub rows: Vec<u32>,
    pub range: Option<(f32, f32)>,
    pub selection: Option<f64>,
    pub repetition: f64,
    pub prefix_rows: u32,
    pub suffix_rows: u32,
    pub cycle: Option<u32>,
    pub sparse_rows: Vec<u32>,
    pub column_stride: Option<u32>,
    pub changed_rows: Option<f64>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ScalarMotion {
    pub hoist: bool,
    pub sink: bool,
    pub rematerialize: bool,
}

/// Bounds and alignment for contiguous, independent CPU ranges. Zero means unset.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RangePolicy {
    pub partition: u32,
    pub group: u32,
    pub batch: u32,
}

/// Secondary CPU resource measurement. Latency validation remains mandatory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceObjective {
    BinarySize,
    PeakMemory,
    Energy,
}

/// Only private, independently produced blocks are eligible. The public
/// slice layout and explicit codec contracts never change.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BlockStorage {
    pub layout: bool,
    pub compress: bool,
    pub compressed_bytes: u32,
    pub compressed_with_input: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    pub storage: BlockStorage,
    pub affinity: CpuAffinity,
    pub affinity_choices: Vec<CpuAffinity>,
    pub sparse_width: Option<u32>,
    pub ranges: RangePolicy,
    pub motion: ScalarMotion,
    pub prefetch: Option<(String,u32)>,
    pub workload: Option<Workload>,
    /// BFS ordinal, zero is the unmodified graph. None selects by static cost.
    pub search_state: Option<usize>,
    pub saturation: Vec<String>,
    pub saturation_budget: Option<(u64, u64)>,
    /// Static target of an explicit e-graph strategy or scalar schedule.
    pub egraph_cpu: Option<crate::egraph::Processor>,
    pub peak_first: bool,
    pub strategy: Option<String>,
    pub strategy_report: Option<(Span, String)>,
    /// Declared changes of the result, applied before any verified equation.
    pub substitutions: Vec<Substitution>,
    /// Limits measured with the author's data before an approximation is chosen.
    pub quality: Vec<(Metric, f64)>,
    pub shapes: std::collections::BTreeMap<(u32, u32), ShapeSchedule>,
    /// Logical (K, N) of a GEMM, independent of the weight layout.
    pub gemm_shapes: std::collections::BTreeMap<(u32, u32), [u64; 3]>,
    pub block: [u64; 3],
    pub full: bool,
    pub threads: Option<u32>,
    pub widths: Vec<u32>,
    pub interleave: Vec<u32>,
    pub thread_choices: Vec<u32>,
    pub parts: Vec<u32>,
    pub shared_ops: Vec<String>,
    pub graph_rules: Vec<String>,
    pub tiled_attention: bool,
    pub softmax_interleave: u32,
    pub reuse: bool,
    /// Local temporary policy inferred by the CPU compiler, not a source binding.
    pub inferred_temporaries: bool,
    /// Only for measured variants of closed graphs. Never fold through a computed value.
    pub direct_input_neg: bool,
    /// A closed, row-independent graph split once around its serial body.
    pub graph_rows: Option<GraphRows>,
    pub reuse_scalars: bool,
    pub reuse_buffers: bool,
    pub reuse_inplace: bool,
    pub inplace_transfers: usize,
    /// Alternative schedules for compile-time calibration of generated kernels.
    pub algorithms: Vec<String>,
    pub optimize_p95: bool,
    pub optimize_throughput: bool,
    pub resource: Option<ResourceObjective>,
    pub sample_rows: Vec<u32>,
    pub sample_width: u32,
    pub sample: GraphSample,
    /// Only the functions emitted by this graph, including its entry point.
    pub sample_functions: std::ops::Range<usize>,
    pub scratch_limit: Option<u64>,
    pub workspace: bool,
    pub workspaces: bool,
    pub extra_scratch_groups: Vec<std::collections::BTreeMap<String, u64>>,
    pub scratch_group: std::collections::BTreeMap<String, u64>,
    /// Graph-generated full writes reusing a dead allocation of sufficient capacity.
    pub buffer_sources: std::collections::BTreeMap<String, String>,
    pub reuse_prepared: bool,
    pub reuse_tiles: bool,
    pub cache_limit: Option<u64>,
    pub gpu_share: Option<u32>,
    /// Núcleos tensor de NVIDIA para los productos de la función.
    pub mma: Option<MmaPolicy>,
    pub device_bytes: Option<u64>,
    pub dependency_bytes: Option<u64>,
    pub dependency_graph: bool,
    pub row_cache: Option<(RowCache, u64, u64)>,
    /// Combined 32-bit input/output words per relative bias memo entry.
    pub mask_memo: Option<u64>,
    /// Repeated read-only scalar slice inputs proved disjoint from all writes.
    pub device_inputs: Vec<(String, u64)>,
    pub reuse_device: bool,
    pub row_parameter_limit: Option<u64>,
    pub row_parameters: Vec<u64>,
}

/// `mma(…)` de un `schedule`: qué teselas usa la GPU en los productos de una función. No cambia el resultado de los de enteros.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmaPolicy {
    /// Las que elija el compilador por los registros que piden.
    Auto,
    /// En una GPU de Apple, una cadena por salida y teselas de 32 × 32 en registros. En las demás, como `Auto`.
    Blocks,
    /// Estas, por orden de `from`.
    Shapes(Vec<MmaShape>),
}

/// Las teselas de un producto desde `from` filas de entrada.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MmaShape {
    pub from: u32,
    /// Filas de pesos y de entrada de cada warp: múltiplos de 16 y de 8.
    pub weights: u32,
    pub inputs: u32,
    /// Warps de cada bloque, por filas de pesos y por filas de entrada.
    pub block: [u32; 2],
    /// Bits por columna en la instrucción, o 0 para los que pidan menos instrucciones.
    pub bits: u32,
    /// Una suma por cada pareja de trozos de los factores, y no una para todas.
    pub split: bool,
    /// Los pesos de cuántas vueltas más adelante se piden ya a la caché de la tarjeta (`prefetch.global.L2`), o 0.
    pub ahead: u32,
    /// Los pesos de la vuelta siguiente se copian a la memoria del bloque mientras se calcula esta (`cp.async`).
    pub copy: MmaCopy,
    /// Solo si sus bloques caben en la tarjeta a la vez, uno por procesador, y ocupan al menos tres de cada cuatro. Si no, la anterior.
    pub once: bool,
}

/// Por dónde pasan los pesos que una forma copia a la memoria del bloque, si lo hace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MmaCopy {
    /// Se leen a registros, como cualquier otro dato.
    #[default]
    No,
    /// `cp.async.cg`: solo por la caché de la tarjeta.
    L2,
    /// `cp.async.ca`: también por la del procesador, donde ya están si los ha pedido otro warp.
    L1,
}

impl MmaShape {
    /// Hasta 256 filas de pesos por 128 de entrada, y bloques de 1024 hilos, que es lo que admite CUDA.
    pub fn legal(&self) -> bool {
        self.weights.is_multiple_of(16) && (16..=256).contains(&self.weights)
            && self.inputs.is_multiple_of(8) && (8..=128).contains(&self.inputs)
            && self.block.iter().all(|w| (1..=32).contains(w)) && self.block[0] * self.block[1] <= 32
            && matches!(self.bits, 0 | 4 | 8 | 16) && self.from > 0 && self.ahead <= 8
    }

    /// ¿Puede ir detrás de esa en la lista? La primera vale siempre y empieza en 1; cada una, más arriba, o a la vez si es `once`.
    pub fn follows(&self, last: Option<&MmaShape>) -> bool {
        match last {
            None => self.from == 1 && !self.once,
            Some(l) => self.from > l.from || (self.once && !l.once && self.from == l.from),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum SampleTarget {
    #[default]
    Rows,
    Prepare,
    Chain(Vec<String>),
    Scan(u8),
    RelativeAttention([u64; 3]),
    Contraction(WeightFormat),
    /// Number of stored weights and column indices in a sampled CSR matrix.
    Csr(u32),
    /// Generated helpers and entry point for each proven branch.
    Dispatch { branches: [std::ops::Range<usize>; 2], axis: DispatchAxis },
}

/// ABI of fixed-shape contraction calibration inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    I8, I8I8, Q4G, Q4GA8, Half, Bfloat,
}

/// Environment budgets are zipped with sample_rows, never sorted for timing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchAxis {
    Rows,
    Threads(Vec<u32>),
    L2(Vec<u32>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Substitution {
    pub rule: String,
    pub scope: Scope,
}

/// Which matches of an approximate rule are replaced, in topological order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Scope {
    All,
    First(u64),
    Last(u64),
    At(Vec<String>),
}

/// Distance between the output of a candidate and the original graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    /// Largest absolute difference of an element.
    MaxError,
    /// Norm of the difference over the norm of the original output.
    Relative,
    /// The same quotient for the worst row.
    WorstRow,
    /// Fraction of rows whose largest element is at another position.
    Argmax,
}

impl Metric {
    pub const ALL: [(Metric, &'static str); 4] = [
        (Metric::MaxError, "max_error"),
        (Metric::Relative, "relative"),
        (Metric::WorstRow, "worst_row"),
        (Metric::Argmax, "argmax"),
    ];
}

/// An approximate rule applied to a graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Approximation {
    pub function: String,
    pub span: Span,
    pub rule: String,
    pub sites: Vec<String>,
    pub candidates: usize,
    /// Chosen by a strategy whose quality limits were measured.
    pub checked: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GraphSample {
    pub target: SampleTarget,
    /// ELL stores one shared array of column indices alongside the weights.
    pub ell_indices: Option<u32>,
    pub selected: bool,
    pub params: Vec<u64>,
    pub output_width: u32,
    pub work: u32,
}

/// Trabajo y memoria que un grafo repite y que una política de `schedule` evitaría sin
/// cambiar el resultado. Se calcula al expandirlo: en Core ya no se distingue el grafo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphSavings {
    pub function: String,
    pub span: Span,
    /// Operaciones con las mismas entradas y demanda que otra anterior (`reuse(common)`).
    pub repeated: Vec<String>,
    /// Temporales de la expansión; 0, como los dos siguientes, si el grafo ya tiene `schedule`.
    pub buffers: usize,
    /// Los que quedarían como valores escalares (`reuse(scalars)`).
    pub scalars: usize,
    /// Los que reciclarían el espacio de otro (`reuse(buffers)`).
    pub recycled: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowCache {
    Partial,
    Prefix,
    /// Automatic prefix reuse must preserve NaN payloads across row shapes.
    CheckedPrefix,
    Incremental,
    Memo,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            storage: BlockStorage::default(),
            sparse_width: None,
            affinity: CpuAffinity::System,
            affinity_choices: Vec::new(),
            ranges: RangePolicy::default(),
            motion: ScalarMotion::default(),
            prefetch: None,
            workload: None,
            search_state: None,
            saturation: Vec::new(),
            saturation_budget: None,
            egraph_cpu: None,
            peak_first: false,
            strategy: None,
            strategy_report: None,
            substitutions: Vec::new(),
            quality: Vec::new(),
            shapes: Default::default(),
            gemm_shapes: Default::default(),
            block: [48, 256, 8],
            full: false,
            threads: None,
            widths: vec![],
            interleave: vec![],
            thread_choices: vec![],
            parts: vec![],
            shared_ops: vec![],
            graph_rules: vec![],
            tiled_attention: false,
            softmax_interleave: 0,
            reuse: false,
            inferred_temporaries: false,
            direct_input_neg: false,
            graph_rows: None,
            reuse_scalars: false,
            reuse_buffers: false,
            reuse_inplace: false,
            inplace_transfers: 0,
            algorithms: vec![],
            optimize_p95: false,
            optimize_throughput: false,
            resource: None,
            sample_rows: Vec::new(),
            sample_width: 0,
            sample: GraphSample::default(),
            sample_functions: 0..0,
            scratch_limit: None,
            workspace: false,
            workspaces: false,
            extra_scratch_groups: Vec::new(),
            scratch_group: Default::default(),
            buffer_sources: Default::default(),
            reuse_prepared: false,
            reuse_tiles: false,
            cache_limit: None,
            gpu_share: None,
            mma: None,
            device_bytes: None,
            dependency_bytes: None,
            dependency_graph: false,
            row_cache: None,
            mask_memo: None,
            device_inputs: Vec::new(),
            reuse_device: false,
            row_parameter_limit: None,
            row_parameters: Vec::new(),
        }
    }
}

/// Direct, independent contraction or preparation expanded by the tensor parser.
/// The corresponding Core loop remains the reference for irregular lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorLayout {
    F32,
    F16,
    Bf16,
    I8,
    Panel16,
    Prepare16,
    Q4g,
    Q4gA8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorLoop {
    pub k: u64,
    pub n: u64,
    pub layout: TensorLayout,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub tensor_loops: std::collections::HashMap<RegionId, TensorLoop>,
    /// Elements per independent panel in explicitly tiled preparations.
    pub prepared_tiles: std::collections::BTreeMap<String, u64>,
    pub prepared_caches: std::collections::BTreeMap<String, u64>,
    /// Unscheduled graphs eligible for exact prefix reuse: row width and parameter lengths.
    pub independent_graphs: std::collections::BTreeMap<String, (u64, Vec<u64>)>,
    pub memoized: std::collections::BTreeMap<String, [u64; 3]>,
    pub relative_attention: std::collections::BTreeMap<String, [u64; 3]>,
    pub schedules: std::collections::BTreeMap<String, Schedule>,
    pub name: String,
    pub version: u32,
    pub types: Vec<TypeDecl>,
    pub foreigns: Vec<ForeignDecl>,
    pub functions: Vec<FnDecl>,
    /// Source-level decisions, before tensor declarations expand to Core.
    pub row_demand: Vec<String>,
    /// Lo que cada grafo tensorial podría ahorrar con una política que no pide.
    pub graph_savings: Vec<GraphSavings>,
    /// Substitutions that change the result of a graph.
    pub approximations: Vec<Approximation>,
    /// Constantes de plantilla que declaran varios valores con `autotune(...)`.
    pub tuned_constants: Vec<TunedConstant>,
    /// Funciones declaradas en `--recipes`: su línea es la de esas bibliotecas unidas.
    pub library_functions: std::collections::BTreeSet<String>,
    /// Arena contigua de todas las regiones RVSDG del módulo.
    pub regions: Vec<Region>,
    /// Arena contigua de todos los nodos RVSDG del módulo.
    pub nodes: Vec<Node>,
}

/// `specialize f = plantilla(autotune(8, 4, 16))`: el autor da los valores y `tune-cpu
/// --constants` elige. Sin perfil vale el primero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TunedConstant {
    /// `f.PARAMETRO`.
    pub name: String,
    pub values: Vec<u64>,
    pub chosen: u64,
}

impl Module {
    pub fn new(name: String, version: u32) -> Self {
        Self {
            name,
            version,
            tensor_loops: Default::default(),
            prepared_tiles: Default::default(),
            prepared_caches: Default::default(),
            independent_graphs: Default::default(),
            memoized: Default::default(),
            relative_attention: Default::default(),
            schedules: Default::default(),
            types: Vec::new(),
            foreigns: Vec::new(),
            functions: Vec::new(),
            row_demand: Vec::new(),
            graph_savings: Vec::new(),
            approximations: Vec::new(),
            tuned_constants: Vec::new(),
            library_functions: Default::default(),
            regions: Vec::new(),
            nodes: Vec::new(),
        }
    }

    pub fn alloc_region(&mut self, region: Region) -> RegionId {
        let id = RegionId(self.regions.len() as u32);
        self.regions.push(region);
        id
    }

    pub fn alloc_node(&mut self, node: Node) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        id
    }

    pub fn region(&self, id: RegionId) -> &Region {
        &self.regions[id.0 as usize]
    }

    pub fn region_mut(&mut self, id: RegionId) -> &mut Region {
        &mut self.regions[id.0 as usize]
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    pub fn node_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[id.0 as usize]
    }

    pub fn find_type(&self, name: &str) -> Option<&TypeDecl> {
        self.types.iter().find(|t| t.name == name)
    }

    pub fn find_foreign(&self, name: &str) -> Option<&ForeignDecl> {
        self.foreigns.iter().find(|f| f.name == name)
    }

    pub fn find_function(&self, name: &str) -> Option<&FnDecl> {
        self.functions.iter().find(|f| f.name == name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutMode {
    LayoutFree,
    ReprC,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypeDecl {
    pub name: String,
    pub layout: LayoutMode,
    pub fields: Vec<(String, TypeExpr)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ForeignDecl {
    pub abi: String,
    pub name: String,
    pub params: Vec<(String, TypeExpr)>,
    pub returns: Vec<TypeExpr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FnDecl {
    pub name: String,
    pub region_params: Vec<String>,
    pub params: Vec<(String, TypeExpr)>,
    pub returns: Vec<(Option<String>, TypeExpr)>,
    pub where_clauses: Vec<WhereClause>,
    pub body: RegionId,
    pub span: Span,
}

impl FnDecl {
    /// Con varios resultados, sin contar los tokens, no hay ABI de C: solo la llaman otras
    /// funciones OSIR, y ni se exporta ni sale en las cabeceras.
    pub fn is_internal(&self) -> bool {
        self.returns.iter().filter(|(_, t)| !t.is_erased()).count() > 1
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WhereClause {
    /// An unsigned 64-bit index into a slice parameter.
    Index { index: String, slice: String },
    Nonzero(String),
    Disjoint(String, String),
    Subregion(String, String),
    LenCmp {
        left: String,
        op: CmpOp,
        right: LenExpr,
    },
    /// `compress(R, codec)`: los slices `shr` de `R` llegan comprimidos con `codec`
    /// ([`crate::compress`]).
    Compress { region: String, codec: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LenExpr {
    LenOf(String),
    Const(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntWidth {
    W8,
    W16,
    W32,
    W64,
    W128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntSem {
    Wrap,
    Trap,
    Sat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatWidth {
    F16,
    F32,
    F64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FloatSem {
    Ieee754,
    Reassoc { ulp: u32 },
    Approx { eps: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicOrd {
    Relaxed,
    Acq,
    Rel,
    AcqRel,
    SeqCst,
}

/// Operación de entrada y salida (spec/io.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoOp {
    /// `(%fd, %err, %w') = io.open(path, flags, w)`
    Open,
    /// `(%n, %err, %w') = io.size(fd, w)`
    Size,
    /// `(%err, %w') = io.preallocate(fd, len, w)`
    Preallocate,
    /// `(%x, %t, %err, %w') = io.map<F>(fd, off, len, w)`
    Map,
    /// `(%x, %t, %err, %w') = io.map_out<F>(fd, off, len, w)`
    MapOut,
    /// `(%n, %err, %s', %w') = io.read(fd, buf, off, s, w)`
    Read,
    /// `(%h, %p, %w') = io.read_start<P>(fd, buf, off, len, s, w)`
    ReadStart,
    /// Best effort, possibly empty. Complete with read_wait.
    ReadAhead,
    /// `(%n, %err, %s', %w') = io.read_wait<P -> R>(h, buf, p, w)`
    ReadWait,
    /// `(%n, %err, %w') = io.write(fd, buf, w)`, o con el token de la región del búfer
    /// `(%n, %err, %s', %w') = io.write(fd, buf, s, w)`
    Write,
    /// `(%err, %w') = io.close(fd, w)`
    Close,
    /// `(%h, %p, %w') = io.write_start<P>(fd, buf, len, s, w)`: escritura en segundo plano.
    WriteStart,
    /// `(%h, %p, %w') = io.pwrite_start<P>(fd, buf, off, len, s, w)`: escritura posicional paralela.
    PwriteStart,
    /// `(%n, %err, %s', %w') = io.write_wait<P -> R>(h, buf, p, w)`
    WriteWait,
    /// `(%n, %err, %s', %w') = io.post(fd, buf, at, len, s, w)`: copia y vuelve sin esperar.
    Post,
    /// `(%err, %w') = io.flush(fd, w)`: espera lo encargado con `io.post`.
    Flush,
    /// `(%n, %err, %s', %w') = io.read_some(fd, buf, at, len, s, w)`: lo que haya.
    ReadSome,
    /// `(%n, %err, %s', %w') = io.write_some(fd, buf, at, len, s, w)`: lo que quepa, sin esperar.
    WriteSome,
    /// `(%n, %err, %s', %w') = io.poll(table, n, wait_ns, s, w)`
    Poll,
    /// `(%fd, %port, %err, %w') = io.listen(addr, port, w)`
    Listen,
    /// `(%fd, %err, %w') = io.accept(fd, w)`: -1 sin error si no hay nadie.
    Accept,
    /// `(%fd, %err, %w') = io.connect(addr, port, wait_ns, w)`
    Connect,
    /// `(%err, %s', %w') = io.allgather(peers, me, buf, cuts, wait_ns, s, w)`: cada equipo pone
    /// `buf[cuts[me]..cuts[me + 1])` y todos acaban con `buf[cuts[0]..cuts[n])` entero.
    Allgather,
    /// `(%h, %p, %w') = io.allgather_start<P>(peers, me, buf, cuts, wait_ns, s, w)`: en segundo plano.
    AllgatherStart,
    /// `(%err, %s', %w') = io.allgather_wait<P -> R>(h, buf, p, w)`
    AllgatherWait,
    /// `(%ns, %w') = io.clock(w)`
    Clock,
    /// `(%n, %err, %s', %w') = io.read_at(fd, buf, at, len, off, s, w)`: lee en `off` sin
    /// mover la posición del fichero. Es la única que puede usar un trabajador de `io.stream`.
    ReadAt,
    /// `(tokens..., %w') = io.stream<feed, work, [order,] drain>(slots, bytes, args..., w)`:
    /// `feed` llena cada puesto y `drain` lo recoge, en orden; `work` va en paralelo entre los
    /// dos. `order` pasa por cada puesto después de `work`, en orden y a la vez que `drain`
    /// recoge los anteriores. Los nombres de las funciones van en `regions` y sus argumentos,
    /// uno detrás de otro ([`stream_args`]).
    ///
    /// `io.stream<feed, fill, work, order, drain>(slots, in, out, args..., w)`: cada puesto son
    /// dos búferes. `feed` y `fill` llenan el de entrada, `fill` en paralelo; `work` lo lee y
    /// llena el de salida mientras `order` lo lee en orden, y `drain` recoge el de salida.
    Stream,
}

/// Puestos que puede tener `io.stream`, como mucho.
pub const STREAM_SLOTS: u64 = 64;

/// El sitio de una función de `io.stream`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamRole {
    Feed,
    Fill,
    Work,
    Order,
    Drain,
}

/// Un búfer del puesto que recibe una función de `io.stream`: el de entrada o el de salida, y
/// si lo escribe. Con un solo búfer por puesto es siempre el de entrada.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSide {
    pub out: bool,
    pub writes: bool,
}

/// ¿Tiene cada puesto dos búferes? Lo dice el número de funciones.
pub fn stream_split(names: &[String]) -> bool {
    names.len() == 5
}

/// El sitio de cada función de `io.stream`, que lleva tres, cuatro o cinco.
pub fn stream_roles(names: &[String]) -> &'static [StreamRole] {
    use StreamRole::*;
    match names.len() {
        5 => &[Feed, Fill, Work, Order, Drain],
        4 => &[Feed, Work, Order, Drain],
        _ => &[Feed, Work, Drain],
    }
}

impl StreamRole {
    /// Los búferes que recibe, en el orden de sus parámetros.
    pub fn sides(self, split: bool) -> &'static [StreamSide] {
        const fn side(out: bool, writes: bool) -> StreamSide {
            StreamSide { out, writes }
        }
        match self {
            StreamRole::Work if split => &const { [side(false, false), side(true, true)] },
            StreamRole::Order if split => &const { [side(false, false)] },
            StreamRole::Drain if split => &const { [side(true, true)] },
            _ => &const { [side(false, true)] },
        }
    }

    /// Los tokens que recibe y devuelve detrás de lo suyo: uno por búfer que escribe y `world`.
    pub fn tokens(self, split: bool) -> usize {
        self.sides(split).iter().filter(|s| s.writes).count() + 1
    }

    /// `feed` y `drain` devuelven antes de todo si se sigue.
    pub fn decides(self) -> bool {
        matches!(self, StreamRole::Feed | StreamRole::Drain)
    }
}

/// Los argumentos de cada función de `io.stream`, sin los que pone la operación (los búferes
/// del puesto, sus tokens y `world`). `None` si alguna no existe o no cuadran.
pub fn stream_args<'a>(m: &Module, names: &[String], args: &'a [Expr]) -> Option<Vec<&'a [Expr]>> {
    let split = stream_split(names);
    let mut rest = args.get(2 + usize::from(split)..args.len().checked_sub(1)?)?;
    let mut parts = Vec::new();
    for (name, role) in names.iter().zip(stream_roles(names)) {
        let own = m.find_function(name)?.params.len().checked_sub(role.sides(split).len() + role.tokens(split))?;
        let (mine, others) = rest.split_at_checked(own)?;
        parts.push(mine);
        rest = others;
    }
    rest.is_empty().then_some(parts)
}

/// Los tokens que devuelve `io.stream`, sin `world`: los de `feed`, `order` y `drain`.
pub fn stream_tokens(m: &Module, names: &[String]) -> Option<usize> {
    let mut n = 0;
    for (name, role) in names.iter().zip(stream_roles(names)) {
        let fixed = usize::from(role.decides()) + role.tokens(stream_split(names));
        n += m.find_function(name)?.returns.len().checked_sub(fixed)?;
    }
    Some(n)
}

impl IoOp {
    /// Posición del código de error entre los resultados de `io.<op>`.
    pub fn err_index(self) -> usize {
        match self {
            IoOp::Open | IoOp::Size | IoOp::Read | IoOp::ReadWait | IoOp::Write | IoOp::WriteWait => 1,
            IoOp::Post | IoOp::ReadSome | IoOp::WriteSome | IoOp::ReadAt | IoOp::Poll | IoOp::Accept | IoOp::Connect => 1,
            IoOp::Map | IoOp::MapOut | IoOp::Listen => 2,
            IoOp::Close | IoOp::Preallocate | IoOp::Flush | IoOp::Allgather | IoOp::AllgatherWait => 0,
            // Los de `io.stream` los tratan sus funciones.
            IoOp::Clock | IoOp::Stream => usize::MAX,
            // Los errores de una operación en segundo plano los da `io.*_wait`.
            IoOp::WriteStart | IoOp::PwriteStart | IoOp::ReadStart | IoOp::ReadAhead | IoOp::AllgatherStart => usize::MAX,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            IoOp::Open => "open",
            IoOp::Size => "size",
            IoOp::Preallocate => "preallocate",
            IoOp::Map => "map",
            IoOp::MapOut => "map_out",
            IoOp::Read => "read",
            IoOp::ReadStart => "read_start",
            IoOp::ReadAhead => "read_ahead",
            IoOp::ReadWait => "read_wait",
            IoOp::Write => "write",
            IoOp::Close => "close",
            IoOp::WriteStart => "write_start",
            IoOp::PwriteStart => "pwrite_start",
            IoOp::WriteWait => "write_wait",
            IoOp::Post => "post",
            IoOp::Flush => "flush",
            IoOp::ReadSome => "read_some",
            IoOp::WriteSome => "write_some",
            IoOp::Poll => "poll",
            IoOp::Listen => "listen",
            IoOp::Accept => "accept",
            IoOp::Connect => "connect",
            IoOp::Allgather => "allgather",
            IoOp::AllgatherStart => "allgather_start",
            IoOp::AllgatherWait => "allgather_wait",
            IoOp::Clock => "clock",
            IoOp::ReadAt => "read_at",
            IoOp::Stream => "stream",
        }
    }

    pub fn from_name(s: &str) -> Option<IoOp> {
        Some(match s {
            "open" => IoOp::Open,
            "size" => IoOp::Size,
            "preallocate" => IoOp::Preallocate,
            "map" => IoOp::Map,
            "map_out" => IoOp::MapOut,
            "read" => IoOp::Read,
            "read_start" => IoOp::ReadStart,
            "read_ahead" => IoOp::ReadAhead,
            "read_wait" => IoOp::ReadWait,
            "write" => IoOp::Write,
            "close" => IoOp::Close,
            "write_start" => IoOp::WriteStart,
            "pwrite_start" => IoOp::PwriteStart,
            "write_wait" => IoOp::WriteWait,
            "post" => IoOp::Post,
            "flush" => IoOp::Flush,
            "read_some" => IoOp::ReadSome,
            "write_some" => IoOp::WriteSome,
            "poll" => IoOp::Poll,
            "listen" => IoOp::Listen,
            "accept" => IoOp::Accept,
            "connect" => IoOp::Connect,
            "allgather" => IoOp::Allgather,
            "allgather_start" => IoOp::AllgatherStart,
            "allgather_wait" => IoOp::AllgatherWait,
            "clock" => IoOp::Clock,
            "read_at" => IoOp::ReadAt,
            "stream" => IoOp::Stream,
            _ => return None,
        })
    }

    /// Regiones entre `<...>`: la nueva de `map`/`map_out` y la pendiente de
    /// `write_start`/`pwrite_start`/`read_start`/`allgather_start`, o `<P -> R>` en las `*_wait`.
    /// En `stream`, las funciones: tres como mínimo ([`stream_roles`]).
    pub fn regions(self) -> usize {
        match self {
            IoOp::Map | IoOp::MapOut | IoOp::WriteStart | IoOp::PwriteStart | IoOp::ReadStart | IoOp::ReadAhead | IoOp::AllgatherStart => 1,
            IoOp::WriteWait | IoOp::ReadWait | IoOp::AllgatherWait => 2,
            IoOp::Stream => 3,
            _ => 0,
        }
    }

    /// Número de argumentos, con el token de `world` al final. En `stream`, los que lleva
    /// siempre: faltan los de sus funciones.
    pub fn arity(self) -> usize {
        match self {
            IoOp::Clock => 1,
            IoOp::Open | IoOp::Preallocate | IoOp::Write | IoOp::Listen | IoOp::Stream => 3,
            IoOp::Size | IoOp::Close | IoOp::Flush | IoOp::Accept => 2,
            IoOp::Map | IoOp::MapOut | IoOp::WriteWait | IoOp::ReadWait | IoOp::AllgatherWait | IoOp::Connect => 4,
            IoOp::WriteStart | IoOp::Read | IoOp::Poll => 5,
            IoOp::PwriteStart | IoOp::ReadStart | IoOp::ReadAhead => 6,
            IoOp::Post | IoOp::ReadSome | IoOp::WriteSome => 6,
            IoOp::ReadAt | IoOp::Allgather | IoOp::AllgatherStart => 7,
        }
    }

    /// Posición del búfer que la operación lee o escribe, si tiene uno.
    pub fn buffer(self) -> Option<usize> {
        match self {
            IoOp::Open | IoOp::Poll => Some(0),
            IoOp::Read
            | IoOp::ReadStart
            | IoOp::ReadAhead
            | IoOp::ReadWait
            | IoOp::ReadSome
            | IoOp::ReadAt
            | IoOp::Write
            | IoOp::WriteStart
            | IoOp::PwriteStart
            | IoOp::WriteWait
            | IoOp::AllgatherWait
            | IoOp::Post
            | IoOp::WriteSome => Some(1),
            IoOp::Allgather | IoOp::AllgatherStart => Some(2),
            IoOp::Size
            | IoOp::Preallocate
            | IoOp::Map
            | IoOp::MapOut
            | IoOp::Close
            | IoOp::Flush
            | IoOp::Listen
            | IoOp::Accept
            | IoOp::Connect
            | IoOp::Clock
            | IoOp::Stream => None,
        }
    }

    /// Escribe en su búfer.
    pub fn writes_buffer(self) -> bool {
        matches!(self, IoOp::Read | IoOp::ReadStart | IoOp::ReadAhead | IoOp::ReadWait | IoOp::ReadSome | IoOp::ReadAt | IoOp::Poll | IoOp::Allgather | IoOp::AllgatherStart | IoOp::AllgatherWait)
    }
}

/// Operación de `atomic.<op>` (lectura, cambio y escritura en un paso).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicOp {
    Add,
    Min,
    Max,
    Xchg,
}

impl AtomicOp {
    pub fn name(self) -> &'static str {
        match self {
            AtomicOp::Add => "add",
            AtomicOp::Min => "min",
            AtomicOp::Max => "max",
            AtomicOp::Xchg => "xchg",
        }
    }
}

impl AtomicOrd {
    pub fn name(self) -> &'static str {
        match self {
            AtomicOrd::Relaxed => "relaxed",
            AtomicOrd::Acq => "acq",
            AtomicOrd::Rel => "rel",
            AtomicOrd::AcqRel => "acq_rel",
            AtomicOrd::SeqCst => "seq_cst",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapMode {
    Own,
    Mut,
    Shr,
    Atomic(AtomicOrd),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EffKind {
    Io,
    Atomic,
    Runtime,
    Unwind,
    Unsafe,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeExpr {
    Unit,
    Bool,
    Int {
        signed: bool,
        width: IntWidth,
        sem: IntSem,
    },
    Float {
        width: FloatWidth,
        sem: FloatSem,
    },
    Slice {
        region: String,
        cap: CapMode,
        elem: Box<TypeExpr>,
    },
    StateToken(String),
    EffectToken(EffKind),
    Opaque(String),
    Named(String),
}

impl TypeExpr {
    /// Bytes de un elemento que `region.view` puede mirar: enteros y flotantes, en los que
    /// cualquier combinación de bits es un valor. Un `bool` no lo cumple.
    pub fn view_bytes(&self) -> Option<u64> {
        match self {
            TypeExpr::Int { width, .. } => Some(match width {
                IntWidth::W8 => 1,
                IntWidth::W16 => 2,
                IntWidth::W32 => 4,
                IntWidth::W64 => 8,
                IntWidth::W128 => 16,
            }),
            TypeExpr::Float { width, .. } => Some(match width {
                FloatWidth::F16 => 2,
                FloatWidth::F32 => 4,
                FloatWidth::F64 => 8,
            }),
            _ => None,
        }
    }

    pub fn is_linear(&self) -> bool {
        matches!(self, TypeExpr::StateToken(_) | TypeExpr::EffectToken(_))
    }

    /// No ocupa nada en el ABI C: los tokens lineales y `unit`.
    pub fn is_erased(&self) -> bool {
        self.is_linear() || *self == TypeExpr::Unit
    }

    pub fn f64_ieee() -> Self {
        TypeExpr::Float {
            width: FloatWidth::F64,
            sem: FloatSem::Ieee754,
        }
    }

    pub fn u64_wrap() -> Self {
        TypeExpr::Int {
            signed: false,
            width: IntWidth::W64,
            sem: IntSem::Wrap,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    /// Nodos en esta región (el orden en el Vec es solo orden de inserción/impresión;
    /// la semántica viene dada por el DAG de dependencias de valores y tokens).
    pub nodes: Vec<NodeId>,
    pub hints: Vec<Hint>,
    pub term: Terminator,
    pub term_at: WrittenAt,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Terminator {
    Return(Vec<Expr>),
    Yield(Vec<(Option<String>, Expr)>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub bindings: Vec<String>,
    pub kind: NodeKind,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Add,
    Mul,
    Min,
    Max,
    BitAnd,
    BitOr,
    BitXor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpistemicTag {
    Claim,
    Guarded,
    Proven,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquivScheme {
    LayoutFreeEquiv,
    LoopFusion,
    SmtCert(String),
}

/// Regla de selección de `alt`: `select = if c1 then i1 else if c2 then i2 else d`.
/// Se ejecuta la rama de la primera condición que se cumple, o `default` si ninguna.
/// Las condiciones solo comparan tamaños, parámetros enteros y constantes (`E506`).
#[derive(Debug, Clone, PartialEq)]
pub struct AltSelect {
    pub arms: Vec<(BoolExpr, usize)>,
    pub default: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, PartialEq)]
pub enum OpSem {
    Int(IntSem),
    Float(FloatSem),
}

/// Una salida de [`NodeKind::ParBlocks`]: `(y, s, w)` de la región `R`, y lo que recibe el cuerpo,
/// `(%yb, %tb)`, de la región nueva `B`.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockOut {
    pub region: String,
    pub block: String,
    pub slice: Expr,
    pub state: Expr,
    /// Elementos de cada bloque.
    pub size: Expr,
    pub slice_var: String,
    pub state_var: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum NodeKind {
    Const {
        lit: Literal,
        ty: TypeExpr,
    },
    PrimOp {
        name: String,
        sem: Option<OpSem>,
        args: Vec<Expr>,
    },
    FieldGet {
        base: Expr,
        field: String,
    },
    SliceLen {
        slice: Expr,
    },
    /// `%y = slice.sub(x, k, n)`: el tramo `x[k..k + n)`, sin copiar y en la misma región que
    /// `x`. Atrapa si no cabe (spec/type-and-effect-rules.md §2.2.12).
    SliceSub {
        slice: Expr,
        at: Expr,
        len: Expr,
    },
    Load {
        region: String,
        slice: Expr,
        index: Expr,
        state: Expr,
    },
    Store {
        region: String,
        slice: Expr,
        index: Expr,
        value: Expr,
        state: Expr,
    },
    RegionAlloc {
        region: String,
        len: Expr,
        elem_ty: TypeExpr,
    },
    RegionEscape {
        from_region: String,
        state: Expr,
        world_state: Expr,
    },
    /// `(%a, %b, %s1, %s2) = region.split<R -> R1, R2>(x, k, s)`: `a = x[0..k)` en `R1`
    /// y `b = x[k..n)` en `R2`, dos subregiones disjuntas de `R`; `k > n` atrapa.
    /// Consume `st<R>` hasta el `region.join` (spec/type-and-effect-rules.md §2.2.5).
    RegionSplit {
        region: String,
        left: String,
        right: String,
        slice: Expr,
        at: Expr,
        state: Expr,
    },
    /// `(%y, %s') = region.freeze<R -> R2>(x, s)`: deja de escribir el buffer `x` de `R`
    /// (consume `st<R>` y no devuelve otro) y da `y`, el mismo contenido como
    /// `slice<R2, shr, T>` de una región nueva que nadie escribe, con `st<R2>`. Así un
    /// buffer local ya escrito se puede leer por índice en la misma función
    /// (spec/type-and-effect-rules.md §2.2.6).
    RegionFreeze {
        region: String,
        frozen: String,
        slice: Expr,
        state: Expr,
    },
    /// `(%x, %t) = region.bytes<C>("texto")`: un texto conocido al compilar, como región
    /// congelada. Va en las constantes del programa: ni se copia ni se construye.
    RegionBytes {
        region: String,
        data: Vec<u8>,
    },
    /// `(%y, %t) = region.view<R -> V, T>(x, s)`: la misma memoria de `x` vista como
    /// elementos `T`, en una región nueva `V`. Consume `st<R>`: mientras haya vista, `R` no se
    /// toca (spec/type-and-effect-rules.md §2.2.7).
    RegionView {
        region: String,
        view: String,
        elem_ty: TypeExpr,
        slice: Expr,
        state: Expr,
    },
    /// `%s = region.unview<V -> R>(t)`: acaba la vista y devuelve `st<R>`.
    RegionUnview {
        view: String,
        region: String,
        state: Expr,
    },
    /// `%s = region.join<R1, R2 -> R>(s1, s2)`: deshace un `region.split` y devuelve
    /// `st<R>`.
    RegionJoin {
        left: String,
        right: String,
        region: String,
        left_state: Expr,
        right_state: Expr,
    },
    /// `(%viejo, %s') = atomic.add<R, orden>(v, i, x, s)` (y `min`, `max`, `xchg`): lee
    /// `v[i]`, escribe `v[i] op x` y devuelve el valor anterior, todo en una operación
    /// atómica. `v` tiene capacidad `atomic(...)`.
    AtomicRmw {
        op: AtomicOp,
        region: String,
        ord: AtomicOrd,
        slice: Expr,
        index: Expr,
        value: Expr,
        state: Expr,
    },
    /// `(%viejo, %s') = atomic.cas<R, orden>(v, i, esperado, nuevo, s)`: si `v[i]` vale
    /// `esperado`, escribe `nuevo`; devuelve siempre el valor anterior.
    AtomicCas {
        region: String,
        ord: AtomicOrd,
        slice: Expr,
        index: Expr,
        expected: Expr,
        new: Expr,
        state: Expr,
    },
    Gamma {
        cond: Expr,
        then_region: RegionId,
        else_region: RegionId,
    },
    /// `(%a_1, ..., %a_k, %s', %t') = theta_seq<R_in, R_out>(in = (x, s), out = (y, t),
    /// init = (e_1, ..., e_k)) |%i, (%a_1, ..., %a_k), %v| { ... yield (w, n_1, ..., n_k) }`.
    /// Con un solo acumulador, `init = e` y `|%i, %a, %v|`. `inits` y `acc_vars` tienen la
    /// misma longitud, al menos 1.
    ///
    /// Con `segment = (L, %j)` (antes de `init`), el recorrido se parte en segmentos
    /// de `L` elementos: al empezar cada uno, los acumuladores vuelven a `init`,
    /// evaluado con `%j` = número de segmento (puede leer, p. ej., `hdr[%j]`). El cuerpo
    /// también ve `%j`. Devuelve los acumuladores finales del último segmento. Los
    /// segmentos son independientes: el backend los reparte entre hilos.
    ///
    /// Con `spans = src` (antes de `segment`), cada vuelta escribe un tramo: `yield
    /// (copy_at = p, copy_len = c, back_dist = d, back_len = m, n_1, ..., n_k)` copia
    /// `src[p..p+c]` y luego `m` elementos de lo ya escrito a distancia `d`, y la vuelta
    /// siguiente empieza en `i + c + m` (spec/type-and-effect-rules.md, regla 8).
    ThetaSeq {
        in_region: String,
        out_region: String,
        in_slice: Expr,
        in_state: Expr,
        out_slice: Expr,
        out_state: Expr,
        spans: Option<Expr>,
        segment: Option<(Expr, String)>,
        inits: Vec<Expr>,
        idx_var: String,
        acc_vars: Vec<String>,
        elem_var: String,
        body: RegionId,
    },
    ParMap {
        in_region: String,
        out_region: String,
        in_slice: Expr,
        in_state: Expr,
        out_slice: Expr,
        out_state: Expr,
        idx_var: String,
        elem_var: String,
        body: RegionId,
    },
    /// `(%a_1, ..., %a_k) = theta_while(max = M, init = (e_1, ..., e_k)) |%k, (%a_1, ..., %a_k)| {
    /// ... yield (continue = c, n_1, ..., n_k) }`: bucle secuencial con salida temprana,
    /// `a = init; for k in 0..M { (c, a) = body(k, a); if !c { break } }`. Devuelve los `a`
    /// finales (los iniciales si `M == 0`). Con un acumulador, `init = e` y `|%k, %a|`. Un
    /// acumulador puede ser el token `st<R>` de una tabla, como en `theta_seq`.
    ThetaWhile {
        max: Expr,
        inits: Vec<Expr>,
        idx_var: String,
        acc_vars: Vec<String>,
        body: RegionId,
    },
    /// `(%n, %s', %t') = par_compact<R_in, R_out>(in = (x, s), out = (out, t)) |%i, %v| {
    /// ... yield (keep = b, value = w) }`: escribe en `out[0..n)`, en el orden de `i`,
    /// los `value` de los elementos con `keep`, y da `n` (`u64<wrap>`). Las posiciones
    /// desde `n` no cambian. Si no caben, atrapa antes de escribir nada.
    ParCompact {
        in_region: String,
        out_region: String,
        in_slice: Expr,
        in_state: Expr,
        out_slice: Expr,
        out_state: Expr,
        idx_var: String,
        elem_var: String,
        body: RegionId,
    },
    ParMapReduce {
        in_region: String,
        out_region: String,
        op: ReduceOp,
        acc_ty: TypeExpr,
        in_slice: Expr,
        in_state: Expr,
        out_slice: Expr,
        out_state: Expr,
        init: Expr,
        idx_var: String,
        elem_var: String,
        body: RegionId,
    },
    /// Bucle paralelo sin slice de entrada: `out[i] = body(i)` para `i in 0..len(out)`.
    /// El cuerpo es puro y puede leer slices `shr` disjuntos de toda escritura.
    ParFor {
        out_region: String,
        out_slice: Expr,
        out_state: Expr,
        idx_var: String,
        body: RegionId,
    },
    /// `(%s1', ..., %sn') = par_blocks<R1 -> B1, ...>(count = N, out = ((y1, s1, w1), ...))
    /// |%b, (%y1b, %t1b), ...| { ... yield (%t1', ...) }`: `N` vueltas independientes. La `b`
    /// recibe de cada salida su bloque `y[b*w, (b + 1)*w)`, un slice de la región nueva `B` con su
    /// token, y puede leerlo y escribirlo en orden cuantas veces quiera. Si `N * w > len(y)`
    /// atrapa antes de empezar. Lo que queda tras el último bloque no cambia.
    ParBlocks {
        count: Expr,
        outs: Vec<BlockOut>,
        idx_var: String,
        body: RegionId,
    },
    /// Reducción pura sobre un rango de enteros:
    /// `acc = init; for d in start..end { acc = acc op body(d) }`. Con `acc_ty`
    /// `reassoc`/`approx` (o un entero `wrap`) la asociación es libre.
    /// Con `lend(%t, ...)` el cuerpo puede leer por índice las regiones de esos tokens, que el
    /// nodo consume y devuelve detrás del resultado.
    Fold {
        op: ReduceOp,
        acc_ty: TypeExpr,
        start: Expr,
        end: Expr,
        init: Expr,
        idx_var: String,
        body: RegionId,
        lend: Vec<Expr>,
    },
    Contract {
        tag: EpistemicTag,
        pred: PredExpr,
        fast: RegionId,
        fallback: RegionId,
        cert: Option<String>,
    },
    /// Ramas equivalentes de un mismo cálculo. Sin `select` se ejecuta la primera;
    /// con `select`, la que diga la regla en cada ejecución.
    Alt {
        branches: Vec<RegionId>,
        equiv: EquivScheme,
        select: Option<AltSelect>,
    },
    /// `variant(when c_0 => { ... }, ..., else => { ... } | select = once|per_call)`
    /// (hoja de ruta, punto 12): ramas elegidas por el autor según la máquina (`env.*`) y,
    /// con `per_call`, según tamaños y parámetros enteros. Se ejecuta la primera rama
    /// cuya condición se cumple, o `otherwise`. Las ramas no tienen que dar lo mismo.
    /// Con `once` la elección se hace en la primera ejecución y se guarda para el resto
    /// del proceso.
    Variant {
        arms: Vec<(BoolExpr, RegionId)>,
        otherwise: RegionId,
        once: bool,
    },
    /// `region_args` y `lend`: las regiones propias que se prestan al código externo mientras dura la llamada, y
    /// sus tokens, en el mismo orden. Los devuelve detrás de los resultados (spec/type-and-effect-rules.md §2.3).
    ForeignCall {
        abi: String,
        callee: String,
        region_args: Vec<String>,
        args: Vec<Expr>,
        lend: Vec<Expr>,
    },
    /// `io.<op>` (spec/io.md): E/S ordenada por `st<world>`. `regions`: la nueva de
    /// `io.map`, la pendiente de `io.write_start` o `[P, R]` de `io.write_wait`.
    Io {
        op: IoOp,
        regions: Vec<String>,
        args: Vec<Expr>,
    },
    /// `lend`: tokens de las regiones que la función llamada solo lee. La llamada los devuelve
    /// detrás de sus resultados (spec/type-and-effect-rules.md §2.2.13).
    Call {
        callee: String,
        region_args: Vec<String>,
        args: Vec<Expr>,
        lend: Vec<Expr>,
    },
    Cast {
        target_ty: TypeExpr,
        value: Expr,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum PredExpr {
    ForAll {
        var: String,
        start: Expr,
        end: Expr,
        body: Box<BoolExpr>,
    },
    Bool(BoolExpr),
}

#[derive(Debug, Clone, PartialEq)]
pub enum BoolExpr {
    And(Box<BoolExpr>, Box<BoolExpr>),
    Or(Box<BoolExpr>, Box<BoolExpr>),
    Not(Box<BoolExpr>),
    Cmp {
        left: Expr,
        op: CmpOp,
        right: Expr,
    },
    Prim {
        name: String,
        args: Vec<Expr>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Var(String),
    Lit(Literal, Option<TypeExpr>),
    Index(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    Bool(bool),
    UInt(u64),
    Float(f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuStrategy {
    Default,
    Serial,
    Split,
}

impl CpuStrategy {
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Serial => "serial",
            Self::Split => "split",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuRule {
    pub strategy: CpuStrategy,
    pub dim: u32,
    pub rows: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Hint {
    Prefetch { slice: String, distance: u32, span: Span },
    Strategy { rule: CpuRule, span: Span },
    TypicalRange {
        expr: Expr,
        lo: u64,
        hi: u64,
        span: Span,
    },
    /// Volumetría esperada (`hint.volume(e, lo..hi, typical = t, name = "n")`): el
    /// tamaño que el autor espera para `e`. Como toda pista, nunca cambia la semántica
    /// (EPI-HINT): solo decide qué variantes emite el compilador (PLAN.md, «Elección de
    /// algoritmo»). `name` nombra la magnitud para los escenarios de un fichero
    /// `--config` (PLAN.md, «Escenarios de despliegue parametrizables»).
    Volume {
        expr: Expr,
        lo: u64,
        hi: u64,
        typical: Option<u64>,
        name: Option<String>,
        span: Span,
    },
    Selectivity {
        field: String,
        prob: f64,
        span: Span,
    },
    Likely {
        expr: Expr,
        prob: f64,
        span: Span,
    },
    /// Cada llamada a la función se sustituye por su cuerpo.
    Inline { span: Span },
}

/// Internal CPU decomposition for an exact, row-local graph profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphRows {
    pub width: u32,
    pub threads: u32,
    pub parts: u32,
    pub single_row: bool,
}
