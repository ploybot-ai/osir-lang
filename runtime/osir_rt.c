// Runtime paralelo ligero de OSIR (cero dependencias externas: POSIX pthreads + C11 atomics).
//
// Materializa el reparto disjunto de `par_map`/`par_for`/`par_map_reduce` en hilos de
// CPU cuando `osir-verify` ha demostrado `disjoint(R_in, R_out)` y la pureza del cuerpo.
//
// Pool persistente: los hilos se crean una vez (bajo demanda) y esperan trabajo
// haciendo *spin* un tiempo acotado antes de dormir en una variable de condición, de
// modo que llamadas consecutivas no pagan `pthread_create` ni la latencia de un
// despertar del sistema. El hilo llamador también ejecuta particiones.
//
// Los baselines C++/Rust multihilo del experimento usan este mismo runtime, para que
// la comparación aísle la generación de código y no la infraestructura de hilos.

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <pthread.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <sched.h>
#endif
#if defined(__linux__)
#include <stdio.h>
#endif
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
#define OSIR_CACHELINE 128
#else
#define OSIR_CACHELINE 64
#endif

#define OSIR_MAX_PARTS 64
// A library called between operations of another CPU thread pool may
// opt for a shorter wait. Preserve the default for consecutive OSIR calls.
#ifndef OSIR_SPIN_ITERS
#define OSIR_SPIN_ITERS (1 << 12)
#endif
#ifndef OSIR_SPIN_CONC
#define OSIR_SPIN_CONC (1 << 9)
#endif

#define OSIR_CLAIM_GEN_SHIFT 33
#define OSIR_CLAIM_GEN_MASK (~((UINT64_C(1) << OSIR_CLAIM_GEN_SHIFT) - UINT64_C(1)))
#define OSIR_CLAIM_DIRECT (UINT64_C(1) << 32)

typedef void (*osir_par_worker_t)(int64_t start, int64_t end, void* ctx);
typedef void (*osir_part_worker_t)(int64_t start, int64_t end, int64_t part, void* ctx);

static inline void osir_cpu_relax(void) {
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

#if defined(__APPLE__)
static _Thread_local int g_qos_set = 0;
#endif

static inline void osir_set_thread_qos(void) {
#if defined(__APPLE__)
    if (!g_qos_set) {
        g_qos_set = 1;
        // Mantiene los hilos de cómputo y envío a GPU en los núcleos P de Apple Silicon.
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
#endif
}

#define OSIR_MAX_POOLS 8

typedef struct {
    // Trabajo en curso (escrito por el llamador antes de publicar `gen`).
    osir_part_worker_t fn;
    void* ctx;
    int64_t total;
    int64_t chunk;
    _Atomic int64_t job_threads;

    // Trabajo actual (`gen`) y reparto de sus particiones en palabras atómicas separadas
    // por línea de caché (`OSIR_CACHELINE`) para evitar falso compartido entre núcleos.
    // En `claim`: bits 63..33 = generación del trabajo (31 bits), bit 32 = modo directo.
    // Con el bit 32 activo, bits 31..0 son la máscara de particiones pendientes (hasta
    // 32), sin la del llamador; sin él, bits 15..8 = número de particiones (<= 64) y
    // bits 7..0 = siguiente partición libre.
    // Un hilo solo reclama una partición si la palabra
    // es de *su* trabajo y quedan particiones, con un único CAS. Con el contador y el
    // número de particiones separados, un hilo que acababa un trabajo podía reclamar un
    // índice del contador y leer el número de particiones del trabajo siguiente:
    // ejecutaba una partición dos veces o con el contexto viejo, y el llamador volvía
    // antes de tiempo (test `runtime_pool_runs_each_part_once_across_jobs_of_different_sizes`).
    // Las escrituras del reparto no invalidan los datos de solo lectura.
    _Alignas(OSIR_CACHELINE) _Atomic uint64_t gen;
    _Alignas(OSIR_CACHELINE) _Atomic uint64_t claim;
    _Alignas(OSIR_CACHELINE) _Atomic int64_t done;
    _Alignas(OSIR_CACHELINE) atomic_flag busy;

    // Hilos dormidos en `cv`. El llamador solo toma `mu` si hay alguno: con los hilos
    // en *spin* (llamadas seguidas), publicar un trabajo no toca el mutex. Protocolo (tipo
    // Dekker, todo `seq_cst`): el que se va a dormir incrementa `sleepers` y después
    // vuelve a leer `gen`; el llamador escribe `gen` y después lee `sleepers`. En el
    // orden total de esas cuatro operaciones, o el llamador ve al durmiente (y lo despierta
    // con el mutex tomado, así que el aviso no puede llegar entre la comprobación y el
    // `pthread_cond_wait`), o el durmiente ve el trabajo nuevo y no se duerme. Un aviso
    // perdido tampoco daría un resultado incorrecto (el llamador ejecuta las particiones
    // que nadie reclama), solo un hilo menos hasta el trabajo siguiente.
    _Alignas(OSIR_CACHELINE) _Atomic int sleepers;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int64_t workers; // hilos del pool creados (sin contar el llamador)

    // Generación anterior al trabajo que creó cada hilo (la escribe el llamador antes de
    // `pthread_create`). Si el hilo leyera `gen` al arrancar, como arrancar tarda más que
    // publicar el trabajo, daría ese trabajo por visto y no participaría: la primera
    // llamada paralela de cada proceso, y la primera que pide más hilos, iba sin los hilos
    // que arrancaban tarde (docs/07 §5.36).
    uint64_t worker_seen0[OSIR_MAX_PARTS];
} osir_pool_t;

typedef struct {
    osir_pool_t* pool;
    int64_t idx;
} osir_worker_arg_t;

static osir_pool_t g_pools[OSIR_MAX_POOLS];
static osir_worker_arg_t g_worker_args[OSIR_MAX_POOLS][OSIR_MAX_PARTS];
static pthread_once_t g_pools_once = PTHREAD_ONCE_INIT;
static _Thread_local int g_in_worker = 0;
// Only enabled in the offline, untimed accounting pass.
#ifdef OSIR_PROGRAM_STATS
static _Atomic uint64_t program_jobs, program_idle, program_peak;
uint64_t osir_program_stat(int i) {
    return i == 0 ? program_jobs : (i == 1 ? program_idle : program_peak);
}
static void program_cache(size_t before, size_t after) {
    uint64_t n=atomic_fetch_add(&program_idle,(uint64_t)after-before)+after-before;
    uint64_t peak=atomic_load(&program_peak);
    while(n>peak && !atomic_compare_exchange_weak(&program_peak,&peak,n)) {}
}
#define osir_rt_scratch_take measured_take
#define osir_rt_scratch_give measured_give
#endif
static _Atomic int g_active_pools = 0;
static _Atomic int64_t g_active_threads = 0;
static int64_t g_max_active_threads = 0; // 0 = sin límite (configurable con OSIR_MAX_ACTIVE_THREADS)

static void osir_pools_init(void) {
    osir_set_thread_qos();
    for (int k = 0; k < OSIR_MAX_POOLS; ++k) {
        pthread_mutex_init(&g_pools[k].mu, NULL);
        pthread_cond_init(&g_pools[k].cv, NULL);
        atomic_flag_clear(&g_pools[k].busy);
    }
    const char* env = getenv("OSIR_MAX_ACTIVE_THREADS");
    if (env && *env) {
        long long v = strtoll(env, NULL, 10);
        if (v > 0) {
            g_max_active_threads = (int64_t)v;
        }
    }
}

static void osir_run_parts(osir_pool_t* pool, uint64_t gen, int64_t worker) {
    const uint64_t tag = gen << OSIR_CLAIM_GEN_SHIFT;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&pool->claim, memory_order_acquire);
        int64_t p;
        for (;;) {
            if ((cur & OSIR_CLAIM_GEN_MASK) != tag) {
                return; // ya es otro trabajo
            }
            unsigned idx;
            uint64_t next;
            if (cur & OSIR_CLAIM_DIRECT) {
                // Repetir el mismo tramo mantiene sus líneas en la caché del
                // núcleo. Si ya lo atendió otro hilo, ayudar a los rezagados.
                uint32_t mask = (uint32_t)(cur & UINT32_C(0xffffffff));
                if (!mask) return;
                uint32_t own = (worker >= 0 && worker < 32) ? (1u << (unsigned)worker) : 0u;
                idx = (mask & own) ? (unsigned)worker : (unsigned)__builtin_ctz(mask);
                next = cur & ~(UINT64_C(1) << idx);
            } else {
                idx = (unsigned)(cur & 0xffu);
                if (idx >= (unsigned)((cur >> 8) & 0xffu)) return;
                next = cur + 1;
            }
            if (atomic_compare_exchange_weak_explicit(&pool->claim, &cur, next, memory_order_acq_rel,
                                                      memory_order_acquire)) {
                p = (int64_t)idx;
                break;
            }
        }
        // La partición `p` es de este trabajo y no ha terminado: el llamador no puede
        // volver ni publicar otro trabajo hasta que acabe, así que `fn`, `ctx`,
        // `total` y `chunk` son los de este trabajo.
        int64_t s = p * pool->chunk;
        int64_t e = s + pool->chunk;
        if (e > pool->total) {
            e = pool->total;
        }
        pool->fn(s, e, p, pool->ctx);
        atomic_fetch_add_explicit(&pool->done, 1, memory_order_release);
    }
}

static void* osir_worker_main(void* raw) {
    osir_worker_arg_t* arg = (osir_worker_arg_t*)raw;
    osir_pool_t* pool = arg->pool;
    int64_t my_index = arg->idx; // 1..N (0 es el llamador)
    uint64_t seen = pool->worker_seen0[my_index];
    g_in_worker = 1;
    osir_set_thread_qos();
    for (;;) {
        uint32_t spins = 0;
        while (atomic_load_explicit(&pool->gen, memory_order_acquire) == seen) {
            uint32_t spin_limit = (uint32_t)(atomic_load_explicit(&g_active_pools, memory_order_relaxed) > 1
                ? OSIR_SPIN_CONC : OSIR_SPIN_ITERS);
            // Spin corto con retroceso progresivo antes de dormir en la variable de condición.
            if (++spins < spin_limit) {
                uint32_t q = spin_limit >> 2;
                if (spins < q) {
                    osir_cpu_relax();
                } else if (spins < (q << 1)) {
                    osir_cpu_relax();
                    osir_cpu_relax();
                } else {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
                    if (spins == (q << 1)) {
                        sched_yield();
                    }
#endif
                    for (int i = 0; i < 4; ++i) {
                        osir_cpu_relax();
                    }
                }
                continue;
            }
            pthread_mutex_lock(&pool->mu);
            atomic_fetch_add_explicit(&pool->sleepers, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&pool->gen, memory_order_seq_cst) == seen) {
                pthread_cond_wait(&pool->cv, &pool->mu);
            }
            atomic_fetch_sub_explicit(&pool->sleepers, 1, memory_order_relaxed);
            pthread_mutex_unlock(&pool->mu);
        }
        seen = atomic_load_explicit(&pool->gen, memory_order_acquire);
        // Solo participan los hilos pedidos por este trabajo.
        if (my_index < atomic_load_explicit(&pool->job_threads, memory_order_relaxed)) {
            osir_run_parts(pool, seen, my_index);
        }
    }
    return 0;
}

// The owner of pool->busy is the only reader/writer of placement data.
// No affinity syscall on the caller, no changes to the partition boundaries.
#if defined(__linux__) && defined(CPU_SETSIZE)
#define OSIR_L3_AFFINITY 1
typedef struct {
    pthread_t workers[OSIR_MAX_PARTS];
    cpu_set_t allowed;
    int l3[CPU_SETSIZE], core[CPU_SETSIZE];
    int topology, mode, anchor, count;
} osir_placement_t;
static osir_placement_t g_placement[OSIR_MAX_POOLS];

static int osir_first_cpu(int cpu, const char* file) {
    char path[160];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/%s", cpu, file);
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    int value;
    int ok = fscanf(f, "%d", &value) == 1;
    fclose(f);
    return ok && value >= 0 && value < CPU_SETSIZE ? value : -1;
}

// The first logical CPU in a sharing list is a group ID, even when
// that CPU is outside the cpuset. Never use a group ID as a target.
static int osir_l3_group(int cpu) {
    for (int i = 0; i < 16; ++i) {
        char file[80];
        snprintf(file, sizeof file, "cache/index%d/level", i);
        int level = osir_first_cpu(cpu, file);
        if (level < 0) break;
        if (level == 3) {
            snprintf(file, sizeof file, "cache/index%d/shared_cpu_list", i);
            return osir_first_cpu(cpu, file);
        }
    }
    return -1;
}

static int osir_read_topology(osir_placement_t* p) {
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &p->allowed)) continue;
        p->l3[i] = osir_l3_group(i);
        p->core[i] = osir_first_cpu(i, "topology/thread_siblings_list");
        if (p->l3[i] < 0 || p->core[i] < 0) return 0;
    }
    return 1;
}

// Prefer physical cores, then compact within the caller's L3 or balance
// across L3 groups. Break ties deterministically by logical CPU number.
static int osir_cpu_order(const osir_placement_t* p, int anchor, int mode, int count, int* order) {
    int used[CPU_SETSIZE] = {0}, load[CPU_SETSIZE] = {0};
    cpu_set_t taken;
    CPU_ZERO(&taken);
    CPU_SET(anchor, &taken);
    ++used[p->core[anchor]];
    ++load[p->l3[anchor]];
    for (int w = 1; w < count; ++w) {
        int best = -1, score = 0;
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (!CPU_ISSET(i, &p->allowed) || CPU_ISSET(i, &taken)) continue;
            int local = p->l3[i] == p->l3[anchor];
            int group = mode == 1 ? !local : load[p->l3[i]];
            int cost = used[p->core[i]] * (OSIR_MAX_PARTS + 1) + group;
            if (best < 0 || cost < score) {
                best = i;
                score = cost;
            }
        }
        if (best < 0) return 0;
        order[w] = best;
        CPU_SET(best, &taken);
        ++used[p->core[best]];
        ++load[p->l3[best]];
    }
    return 1;
}

static int osir_place(int pool_idx, int mode, int count, cpu_set_t mask) {
    osir_placement_t* p = &g_placement[pool_idx];
    if (!mode && !p->mode) return count;
    if (!mode && sched_getaffinity(0, sizeof mask, &mask) != 0) return 1;
    int anchor = mode ? sched_getcpu() : -1;
    if (anchor < 0 || anchor >= CPU_SETSIZE || !CPU_ISSET(anchor, &mask)) mode = 0;
    if (count <= 1) return 1;
    if (!CPU_EQUAL(&p->allowed, &mask)) {
        p->allowed = mask;
        p->topology = -1;
        p->count = 0;
    } else if (mode && p->mode == mode && p->anchor == anchor && p->count >= count) {
        return count;
    }
    if (mode && p->topology < 0) p->topology = osir_read_topology(p);
    if (mode && !p->topology && !p->mode && p->count == count) return count;
    int order[OSIR_MAX_PARTS];
    if (mode && (!p->topology || !osir_cpu_order(p, anchor, mode, count, order))) mode = 0;
    int n = (int)g_pools[pool_idx].workers;
    for (int w = 1; w <= n; ++w) {
        cpu_set_t target = mask;
        if (mode && w < count) {
            CPU_ZERO(&target);
            CPU_SET(order[w], &target);
        }
        if (pthread_setaffinity_np(p->workers[w], sizeof target, &target)) {
            // A partial update must never run a job on a stale CPU mask.
            p->mode = -1;
            p->count = 0;
            return 1;
        }
    }
    p->mode = mode;
    p->anchor = anchor;
    p->count = count;
    return count;
}
#endif

static void osir_ensure_workers(osir_pool_t* pool, int pool_idx, int64_t wanted) {
    if (wanted > OSIR_MAX_PARTS - 1) {
        wanted = OSIR_MAX_PARTS - 1;
    }
    while (pool->workers < wanted) {
        pthread_t th;
        int64_t idx = pool->workers + 1;
        // Solo el llamador que tiene `pool->busy` crea hilos y cambia `pool->gen`.
        pool->worker_seen0[idx] = atomic_load_explicit(&pool->gen, memory_order_relaxed);
        g_worker_args[pool_idx][idx].pool = pool;
        g_worker_args[pool_idx][idx].idx = idx;
        if (pthread_create(&th, 0, osir_worker_main, &g_worker_args[pool_idx][idx]) != 0) {
            break; // sin más hilos: el llamador y los existentes harán el trabajo
        }
#ifdef OSIR_L3_AFFINITY
        g_placement[pool_idx].workers[idx] = th;
#endif
        pthread_detach(th);
        pool->workers++;
    }
}

#ifdef __cplusplus
extern "C"
#endif
uint64_t osir_rt_env(int32_t q);

static void osir_dispatch_placed(int64_t total, int64_t chunk, int64_t parts, int64_t threads,
                                 osir_part_worker_t fn, void* ctx, int mode) {
#ifndef OSIR_L3_AFFINITY
    (void)mode;
#else
    cpu_set_t mask = {0};
    if (mode && parts > 1 && threads > 1 && !g_in_worker) {
        if (sched_getaffinity(0, sizeof mask, &mask) != 0) {
            mode = 0;
        } else {
            int allowed = CPU_COUNT(&mask);
            if (allowed < threads) threads = allowed;
        }
        uint64_t limit = osir_rt_env(2);
        if (limit > 0 && limit < (uint64_t)threads) threads = (int64_t)limit;
    }
#endif
    if (parts <= 1 || threads <= 1 || g_in_worker) {
        // Secuencial (o llamada anidada dentro de un trabajador del pool).
        for (int64_t p = 0; p < parts; ++p) {
            int64_t s = p * chunk;
            int64_t e = s + chunk < total ? s + chunk : total;
            fn(s, e, p, ctx);
        }
        return;
    }
    pthread_once(&g_pools_once, osir_pools_init);
    osir_set_thread_qos();
    int64_t reserved = 0;
    int64_t eff_threads = threads;
    if (g_max_active_threads > 0) {
        int64_t cur = atomic_load_explicit(&g_active_threads, memory_order_relaxed);
        for (;;) {
            int64_t avail = g_max_active_threads - cur;
            int64_t want = avail >= threads ? threads : (avail > 1 ? avail : 1);
            if (want <= 1) {
                eff_threads = 1;
                break;
            }
            if (atomic_compare_exchange_weak_explicit(&g_active_threads, &cur, cur + want,
                                                      memory_order_acq_rel, memory_order_relaxed)) {
                reserved = want;
                eff_threads = want;
                break;
            }
        }
        if (eff_threads <= 1) {
            for (int64_t p = 0; p < parts; ++p) {
                int64_t s = p * chunk;
                int64_t e = s + chunk < total ? s + chunk : total;
                fn(s, e, p, ctx);
            }
            return;
        }
    }
    int pool_idx = -1;
    for (int k = 0; k < OSIR_MAX_POOLS; ++k) {
        if (!atomic_flag_test_and_set_explicit(&g_pools[k].busy, memory_order_acquire)) {
            pool_idx = k;
            break;
        }
    }
    if (pool_idx < 0) {
        if (reserved > 0) {
            atomic_fetch_sub_explicit(&g_active_threads, reserved, memory_order_release);
        }
        // Todos los pools están ocupados: ejecutar en el hilo llamador.
        for (int64_t p = 0; p < parts; ++p) {
            int64_t s = p * chunk;
            int64_t e = s + chunk < total ? s + chunk : total;
            fn(s, e, p, ctx);
        }
        return;
    }
#ifdef OSIR_PROGRAM_STATS
    atomic_fetch_add(&program_jobs,1);
#endif
    atomic_fetch_add_explicit(&g_active_pools, 1, memory_order_relaxed);
    osir_pool_t* pool = &g_pools[pool_idx];
    osir_ensure_workers(pool, pool_idx, eff_threads - 1);
#ifdef OSIR_L3_AFFINITY
    int available = (int)(eff_threads <= pool->workers + 1 ? eff_threads : pool->workers + 1);
    if (mode || g_placement[pool_idx].mode)
        eff_threads = osir_place(pool_idx, mode, available, mask);
#endif
    pool->fn = fn;
    pool->ctx = ctx;
    pool->total = total;
    pool->chunk = chunk;
    atomic_store_explicit(&pool->job_threads, eff_threads, memory_order_relaxed);
    atomic_store_explicit(&pool->done, 0, memory_order_relaxed);
    // Solo el llamador que tiene `pool->busy` cambia `pool->gen`.
    uint64_t gen = atomic_load_explicit(&pool->gen, memory_order_relaxed) + 1;
    // Con una partición por hilo (hasta 32) el llamador empieza la primera
    // inmediatamente. Las demás siguen disponibles aunque falten hilos.
    int direct = parts == eff_threads && parts <= 32;
    uint32_t direct_mask = direct
        ? (uint32_t)(((UINT64_C(1) << (unsigned)parts) - UINT64_C(1)) & ~UINT64_C(1))
        : 0u;
    uint64_t pending = direct ? (OSIR_CLAIM_DIRECT | (uint64_t)direct_mask) : ((uint64_t)parts << 8);
    atomic_store_explicit(&pool->claim, (gen << OSIR_CLAIM_GEN_SHIFT) | pending, memory_order_release);
    atomic_store_explicit(&pool->gen, gen, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleepers, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv);
        pthread_mutex_unlock(&pool->mu);
    }

    g_in_worker = 1;
    if (direct) fn(0, chunk, 0, ctx);
    osir_run_parts(pool, gen, 0);
    g_in_worker = 0;
    // Espera girando con retroceso progresivo; solo cedemos el hilo si el retraso es largo
    // para evitar llamadas continuas a swtch_pri/sched_yield en desequilibrios cortos.
    uint32_t done_spins = 0;
    while (atomic_load_explicit(&pool->done, memory_order_acquire) < parts - direct) {
        ++done_spins;
        if (done_spins < 1024u) {
            osir_cpu_relax();
        } else if (done_spins < 65536u) {
            for (int i = 0; i < 4; ++i) {
                osir_cpu_relax();
            }
        } else {
            for (int i = 0; i < 8; ++i) {
                osir_cpu_relax();
            }
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
            if ((done_spins & 1023u) == 0u) {
                sched_yield();
            }
#endif
        }
    }
    atomic_fetch_sub_explicit(&g_active_pools, 1, memory_order_relaxed);
    if (reserved > 0) {
        atomic_fetch_sub_explicit(&g_active_threads, reserved, memory_order_release);
    }
    atomic_flag_clear_explicit(&pool->busy, memory_order_release);
}

static void osir_dispatch(int64_t total, int64_t chunk, int64_t parts, int64_t threads,
                          osir_part_worker_t fn, void* ctx) {
    osir_dispatch_placed(total, chunk, parts, threads, fn, ctx, 0);
}

#ifdef __cplusplus
extern "C" {
#endif

// The closed relative_bias expansion reads four complete slices and uses
// only the length of scratch. Its mutable output is disjoint from all five.
// Each slot stores the four keys followed by the result, without padding.
typedef void (*osir_bias_fn)(const float *, int64_t, const uint32_t *, int64_t,
                             const float *, int64_t, const uint32_t *, int64_t,
                             const float *, int64_t, float *, int64_t);
void osir_rt_memo_bias(osir_bias_fn compute, const float *x, int64_t nx,
                       const uint32_t *r, int64_t nr, const float *c, int64_t nc,
                       const uint32_t *p, int64_t np, const float *s, int64_t ns,
                       float *y, int64_t ny, uint64_t cap, uint64_t *state, uint32_t *data) {
    const void *keys[] = {x, r, c, p};
    const uint64_t sizes[] = {(uint64_t)nx, (uint64_t)nr, (uint64_t)nc, (uint64_t)np, (uint64_t)ny};
    uint64_t room = cap;
    for (size_t j=0; j<5; ++j) {
        if (ns != ny || !sizes[j] || sizes[j] > room) {
            compute(x,nx,r,nr,c,nc,p,np,s,ns,y,ny);
            return;
        }
        room -= sizes[j];
    }
    for (size_t i=0; i<4; ++i) {
        if (memcmp(state+5*i, sizes, sizeof(sizes))) continue;
        uint32_t *slot = data + cap*i;
        size_t j=0;
        for (; j<4; ++j) {
            if (memcmp(slot, keys[j], sizes[j]*4)) break;
            slot += sizes[j];
        }
        if (j==4) {
            memcpy(y, slot, sizes[4]*4);
            return;
        }
    }
    compute(x,nx,r,nr,c,nc,p,np,s,ns,y,ny);
    const size_t next = state[20]++ % 4;
    uint32_t *slot = data + cap*next;
    for (size_t j=0; j<4; ++j) {
        memcpy(slot, keys[j], sizes[j]*4);
        slot += sizes[j];
    }
    memcpy(slot, y, sizes[4]*4);
    memcpy(state+5*next, sizes, sizeof(sizes));
}

// Cache storage is internal TLS in each generated function. Never retain a
// caller pointer. Only the whole-call mode permits dependencies across rows.
typedef void (*osir_row_fn)(const float *, int64_t, float *, int64_t);

void osir_rt_reuse_rows(osir_row_fn compute, const float *x, int64_t nx,
                        float *y, int64_t ny, uint64_t width, uint64_t cap,
                        uint64_t mode, uint64_t *state, float *data) {
    if (nx <= 0 || nx != ny || (uint64_t)nx > cap || !width || nx % width) {
        compute(x, nx, y, ny);
        return;
    }
    const size_t n = (size_t)nx, bytes = n * sizeof(float);
    if (mode == 2) {
        // Four complete input/output pairs with round-robin replacement.
        for (size_t i = 0; i < 4; ++i) {
            float *slot = data + 2 * cap * i;
            if (state[i] == n && !memcmp(slot, x, bytes)) {
                memcpy(y, slot + cap, bytes);
                return;
            }
        }
        compute(x, nx, y, ny);
        const size_t next = state[4]++ % 4;
        float *slot = data + 2 * cap * next;
        memcpy(slot, x, bytes);
        memcpy(slot + cap, y, bytes);
        state[next] = n;
        return;
    }

    size_t common = state[0] < n ? state[0] : n;
    float *out = data + cap;
    if (mode == 3 || mode == 4 || (mode == 1 && width != n)) {
        // An insertion or deletion shifts the suffix. Match it from the
        // two ends without overlapping the prefix in either version.
        size_t left = 0, right = 0;
        while (left < common && !memcmp(data + left, x + left, width * sizeof(float)))
            left += width;
        while (mode == 3 && right < common - left &&
               !memcmp(data + state[0] - right - width, x + n - right - width,
                       width * sizeof(float)))
            right += width;
        memcpy(y, out, left * sizeof(float));
        if (right)
            memcpy(y + n - right, out + state[0] - right, right * sizeof(float));
        size_t changed = n - left - right;
        if (changed) compute(x + left, changed, y + left, changed);
        // A different row count can select a different vector kernel.
        // With several NaNs the payload may depend on the operand order.
        // For automatic prefixes, retry the original shape if the assembled
        // result contains non-finite values. Inspect bits without FP ops.
        if (mode == 4 && left && (changed || n != state[0])) {
            uint32_t special = 0;
            for (size_t i = 0; i < n; ++i) {
                uint32_t bits;
                memcpy(&bits, y + i, sizeof bits);
                special |= (bits & 0x7f800000u) == 0x7f800000u;
            }
            if (special) {
                compute(x, nx, y, ny);
                state[0] = 0;
                return;
            }
        }
        // Keep the prefix and any suffix that stayed at the same offset.
        size_t update = state[0] == n ? changed : n - left;
        if (update) {
            memcpy(data + left, x + left, update * sizeof(float));
            memcpy(out + left, y + left, update * sizeof(float));
        }
        state[0] = n;
        return;
    }
    // A prepared matrix is one complete row. A changed tail can reject
    // a large panel early. Hits always require full bitwise equality.
    if (width == n) {
        if (state[0] && !memcmp(data+n-1, x+n-1, sizeof(float)) && !memcmp(data, x, bytes)) {
            memcpy(y, out, bytes);
        } else {
            compute(x, nx, y, ny);
            memcpy(data, x, bytes);
            memcpy(out, y, bytes);
            state[0] = n;
        }
        return;
    }
    // Compute contiguous runs of misses. Keep an unchanged prefix in place.
    size_t start = 0, first_changed = common;
    for (size_t i = 0; i < common; i += width) {
        if (memcmp(data + i, x + i, width * sizeof(float))) {
            if (i < first_changed) first_changed = i;
            continue;
        }
        if (start < i) compute(x + start, i - start, y + start, i - start);
        memcpy(y + i, out + i, width * sizeof(float));
        start = i + width;
    }
    if (start < n) compute(x + start, n - start, y + start, n - start);
    if (first_changed < n) {
        memcpy(data + first_changed, x + first_changed, (n-first_changed)*sizeof(float));
        memcpy(out + first_changed, y + first_changed, (n-first_changed)*sizeof(float));
    }
    state[0] = n;
}

// One idle block per calling thread, shared by opted-in graphs. A checked-out
// block is detached, so reentrant calls cannot overwrite their caller's data.
// Use libc free as the thread destructor, even if a library is later unloaded.
typedef struct {
    size_t bytes;
    uint64_t padding;
} osir_scratch_header;

static pthread_once_t scratch_once = PTHREAD_ONCE_INIT;
static pthread_key_t scratch_key;
static int scratch_ready;

static void scratch_init(void) {
    scratch_ready = pthread_key_create(&scratch_key, free) == 0;
}

// Keep the libc destructor registered during a loan. Cache only the live
// loan, never an idle address: a later pthread destructor may call us
// after libc has already cleared the key and freed its value.
static _Thread_local osir_scratch_header *scratch_borrowed;
static _Thread_local int scratch_has_key;

static osir_scratch_header *scratch_idle(void) {
    return scratch_has_key && !scratch_borrowed ? pthread_getspecific(scratch_key) : NULL;
}

static void scratch_drop(void) {
    osir_scratch_header *old = scratch_idle();
    if (old && pthread_setspecific(scratch_key, NULL) == 0) {
        free(old);
    }
}

// Buffers of matrix products in single-threaded modules: up to four blocks per calling
// thread, so callers never share a cache line. Threaded modules use the process-wide pool
// below. A block keeps its key while lent and only its mark changes. Always look it up
// through the key: libc clears it before running the destructor, which is libc free.
#define OSIR_PACK_SLOTS 4
#define OSIR_PACK_HEADER 64
#define OSIR_PACK_MAX (128u * 1024u * 1024u)

typedef struct {
    size_t cap;
    int lent, kept;
} osir_pack_block;

static pthread_once_t pack_once = PTHREAD_ONCE_INIT;
static pthread_key_t pack_keys[OSIR_PACK_SLOTS];
static int pack_slots;

static void pack_init(void) {
    while (pack_slots < OSIR_PACK_SLOTS && pthread_key_create(&pack_keys[pack_slots], free) == 0) ++pack_slots;
}

void *osir_rt_pack_alloc(int64_t bytes) {
    size_t need = bytes <= 0 ? 64u : ((size_t)bytes + 63u) & ~(size_t)63u;
    pthread_once(&pack_once, pack_init);
    // The smallest idle block that fits. Without one, an empty slot or the smallest idle block.
    osir_pack_block *best = NULL, *old = NULL;
    int slot = -1;
    for (int i = 0; i < pack_slots; ++i) {
        osir_pack_block *b = pthread_getspecific(pack_keys[i]);
        if (!b) {
            if (slot < 0 || old) slot = i;
            old = NULL;
        } else if (!b->lent) {
            if (b->cap >= need) {
                if (!best || b->cap < best->cap) best = b;
            } else if (slot < 0 || (old && b->cap < old->cap)) {
                slot = i;
                old = b;
            }
        }
    }
    if (!best) {
        void *block = NULL;
        if (posix_memalign(&block, 64, need + OSIR_PACK_HEADER) != 0) return NULL;
        best = block;
        best->cap = need;
        best->kept = need <= OSIR_PACK_MAX && slot >= 0 && pthread_setspecific(pack_keys[slot], best) == 0;
        if (best->kept) free(old);
    }
    best->lent = 1;
    return (char *)best + OSIR_PACK_HEADER;
}

void osir_rt_pack_free(void *ptr) {
    if (!ptr) return;
    osir_pack_block *b = (osir_pack_block *)((char *)ptr - OSIR_PACK_HEADER);
    if (b->kept) b->lent = 0;
    else free(b);
}

void osir_rt_scratch_trim(void) {
    scratch_drop();
    pthread_once(&pack_once, pack_init);
    for (int i = 0; i < pack_slots; ++i) {
        osir_pack_block *old = pthread_getspecific(pack_keys[i]);
        if (old && !old->lent && pthread_setspecific(pack_keys[i], NULL) == 0) free(old);
    }
}

void *osir_rt_scratch_take(uint64_t elements, uint64_t slots, uint64_t limit) {
    if (!slots || slots > (SIZE_MAX - sizeof(osir_scratch_header)) / sizeof(float)) return NULL;
    size_t scale = (size_t)slots * sizeof(float);
    if (elements > (SIZE_MAX - sizeof(osir_scratch_header)) / scale) return NULL;
    size_t bytes = elements ? (size_t)elements * scale : 1;
    osir_scratch_header *old = scratch_idle();
    if (old && old->bytes > limit) {
        scratch_drop();
    } else if (old && old->bytes >= bytes) {
        scratch_borrowed = old;
        return old + 1;
    }
    osir_scratch_header *block = (osir_scratch_header *)malloc(sizeof(*block) + bytes);
    if (!block) return NULL;
    block->bytes = bytes;
    return block + 1;
}

void osir_rt_scratch_give(void *ptr, uint64_t limit) {
    if (!ptr) return;
    osir_scratch_header *block = (osir_scratch_header *)ptr - 1;
    if (block == scratch_borrowed) {
        scratch_borrowed = NULL;
        if (block->bytes > limit) scratch_drop();
        return;
    }
    osir_scratch_header *old = scratch_idle();
    if (block->bytes > limit || (old && old->bytes >= block->bytes && old->bytes <= limit)) {
        if (old && old->bytes > limit) scratch_drop();
        free(block);
        return;
    }
    pthread_once(&scratch_once, scratch_init);
    if (scratch_ready && pthread_setspecific(scratch_key, block) == 0) {
        scratch_has_key = 1;
        scratch_borrowed = NULL;
        free(old);
    } else {
        free(block);
    }
}

#ifdef OSIR_PROGRAM_STATS
#undef osir_rt_scratch_take
#undef osir_rt_scratch_give
static size_t idle_bytes(void) {
    osir_scratch_header *h = scratch_idle();
    return h ? h->bytes : 0;
}
void *osir_rt_scratch_take(uint64_t elements, uint64_t slots, uint64_t limit) {
    size_t before = idle_bytes();
    void *result = measured_take(elements, slots, limit);
    program_cache(before, idle_bytes());
    return result;
}
void osir_rt_scratch_give(void *ptr, uint64_t limit) {
    size_t before = idle_bytes();
    measured_give(ptr, limit);
    program_cache(before, idle_bytes());
}
#endif

// Particiones por hilo. Con una por hilo, el más lento marca el tiempo: el M4 mezcla
// núcleos rápidos (P) y lentos (E), y un hilo desalojado por otro proceso retrasa a
// todos. Con varias, los hilos que acaban antes cogen las que quedan (contador atómico
// en `osir_run_parts`). Medido en docs/07 §5.9: MLP 768×3072×768 con 8 hilos 1,39-1,45×
// más rápido y `evaluate_orders` 1,08×. Cada partición extra cuesta un CAS, así que el
// código generado pide un grano mayor cuando el trabajo por elemento es pequeño.
#ifndef OSIR_PARTS_PER_THREAD
#define OSIR_PARTS_PER_THREAD 4
#endif
#if OSIR_PARTS_PER_THREAD < 1 || OSIR_PARTS_PER_THREAD > OSIR_MAX_PARTS
#error "OSIR_PARTS_PER_THREAD must be between 1 and OSIR_MAX_PARTS"
#endif

// Tamaño de bloque que divide `[0, total)` en como mucho `OSIR_PARTS_PER_THREAD * num_threads` (y nunca
// más de `OSIR_MAX_PARTS`) particiones contiguas de al menos `grain` elementos y llama
// a `worker(start, end, part, ctx)` para cada una, repartidas entre `num_threads`
// hilos. El número de particiones solo depende de `total`, `num_threads` y `grain`,
// así que la combinación de parciales en orden de partición es determinista.
// Modo lote de --target=auto (osir_dot.c): antes de trabajar en la CPU, espera lo que
// haya encolado en la GPU, que puede estar escribiendo lo que se va a leer.
void (*osir_rt_antes_cpu)(void);

int64_t osir_rt_chunk(int64_t total, int64_t num_threads, int64_t grain) {
    if (total <= 0) {
        return 0;
    }
    if (grain < 1) {
        grain = 1;
    }
    if (num_threads < 1) {
        num_threads = 1;
    }
    if (num_threads > OSIR_MAX_PARTS) {
        num_threads = OSIR_MAX_PARTS;
    }
    int64_t parts = total / grain;
    if (parts < 1) {
        parts = 1;
    }
    if (num_threads > 1 && parts > num_threads * OSIR_PARTS_PER_THREAD) {
        parts = num_threads * OSIR_PARTS_PER_THREAD;
    } else if (num_threads == 1) {
        parts = 1;
    }
    if (parts > OSIR_MAX_PARTS) {
        parts = OSIR_MAX_PARTS;
    }
    return 1 + (total - 1) / parts;
}

static int64_t osir_parts(int64_t total, int64_t num_threads, int64_t grain,
                          osir_part_worker_t worker, void* ctx, int64_t active) {
    if (total <= 0) return 0;
    if (num_threads > OSIR_MAX_PARTS) num_threads = OSIR_MAX_PARTS;
    int64_t chunk = osir_rt_chunk(total, num_threads, grain);
    int64_t parts = 1 + (total - 1) / chunk;
    if (active > 0 && active < num_threads) num_threads = active;
    osir_dispatch(total, chunk, parts, num_threads, worker, ctx);
    return parts;
}

// Devuelve el número de particiones (índices 0..n-1, en orden de `start`).
int64_t osir_rt_par_for_parts(int64_t total, int64_t num_threads, int64_t grain,
                              osir_part_worker_t worker, void* ctx) {
    if (osir_rt_antes_cpu) osir_rt_antes_cpu();
    return osir_parts(total, num_threads, grain, worker, ctx, 0);
}

int64_t osir_rt_affinity_parts(int64_t total, int64_t threads, int64_t grain,
                               osir_part_worker_t worker, void* ctx, int32_t mode) {
    if (osir_rt_antes_cpu) osir_rt_antes_cpu();
    if (total <= 0) return 0;
    if (threads > OSIR_MAX_PARTS) threads = OSIR_MAX_PARTS;
    int64_t chunk = osir_rt_chunk(total, threads, grain);
    int64_t parts = 1 + (total - 1) / chunk;
    osir_dispatch_placed(total, chunk, parts, threads, worker, ctx, mode == 1 || mode == 2 ? mode : 0);
    return parts;
}

// Schedule exact, independent rows only. Dispatch indices of whole parts
// so rounding a boundary never overflows the last element of a long slice.
typedef struct {
    osir_part_worker_t worker;
    void *ctx;
    int64_t total, chunk;
} osir_grouped_job;

static void osir_grouped_worker(int64_t start, int64_t end, int64_t part, void *ctx) {
    (void)start;
    (void)end;
    const osir_grouped_job *job = ctx;
    int64_t lo = part * job->chunk;
    int64_t hi = job->chunk >= job->total - lo ? job->total : lo + job->chunk;
    job->worker(lo, hi, part, job->ctx);
}

int64_t osir_rt_grouped_affinity(int64_t total, int64_t threads, int64_t grain,
                              osir_part_worker_t worker, void *ctx,
                              int64_t limit, int64_t group, int64_t batch, int32_t mode) {
    if (osir_rt_antes_cpu) osir_rt_antes_cpu();
    if (total <= 0) return 0;
    if (threads > OSIR_MAX_PARTS) threads = OSIR_MAX_PARTS;
    if (group < 1) group = 1;
    int64_t chunk = osir_rt_chunk(total, threads, grain > batch ? grain : batch);
    if (limit > 0) {
        int64_t floor = 1 + (total - 1) / limit;
        if (floor > chunk) chunk = floor;
    }
    int64_t missing = (group - chunk % group) % group;
    chunk = missing > total - chunk ? total : chunk + missing;
    int64_t parts = 1 + (total - 1) / chunk;
    osir_grouped_job job = { worker, ctx, total, chunk };
    osir_dispatch_placed(parts, 1, parts, threads, osir_grouped_worker, &job,
                         mode == 1 || mode == 2 ? mode : 0);
    return parts;
}

int64_t osir_rt_grouped_parts(int64_t total, int64_t threads, int64_t grain,
                              osir_part_worker_t worker, void *ctx,
                              int64_t limit, int64_t group, int64_t batch) {
    return osir_rt_grouped_affinity(total, threads, grain, worker, ctx, limit, group, batch, 0);
}

typedef struct {
    osir_par_worker_t fn;
    void* ctx;
} osir_compat_t;

static void osir_compat_worker(int64_t s, int64_t e, int64_t part, void* ctx) {
    (void)part;
    osir_compat_t* c = (osir_compat_t*)ctx;
    c->fn(s, e, c->ctx);
}

// API anterior (usada por el motor LLM): secuencial por debajo de 4096 elementos; si
// no, las particiones de `osir_rt_par_for_parts`.
void osir_rt_par_for(int64_t total, int64_t num_threads, osir_par_worker_t worker, void* ctx) {
    if (total <= 0) {
        return;
    }
    osir_compat_t c = {worker, ctx};
    int64_t grain = (num_threads <= 1 || total < 4096) ? total : 1;
    (void)osir_rt_par_for_parts(total, num_threads, grain, osir_compat_worker, &c);
}

// ---------------------------------------------------------------------------
// Tabla de decisiones en ejecución (`osirc ... --runtime-table`, hoja de ruta, punto 11)
// ---------------------------------------------------------------------------
// Cada umbral de tamaño que el código compara en cada llamada es una variable global del
// módulo (`@osir_t.<función>.<orden>`), leída con una carga atómica sin orden. El módulo
// exporta `osir_tabla_cargar_<módulo>` y `osir_tabla_exportar_<módulo>`, que llaman a
// estas dos funciones con sus claves, rangos y direcciones. Formato, en enteros de 64
// bits: [MAGIA "OSIRTAB1", VERSION, huella del módulo, n, (clave, valor) x n].
// Solo entran decisiones entre variantes con el mismo resultado bit a bit, así que
// cualquier tabla da el mismo resultado; una tabla mal formada, de otra versión o de otro
// módulo, con una clave repetida o con un valor fuera de rango se rechaza entera (-1) sin
// tocar nada. Las claves que el módulo no tiene se ignoran (otra función).

#define OSIR_TABLA_MAGIA 0x314241545249534FULL
#define OSIR_TABLA_VERSION 1u

int64_t osir_rt_tabla_cargar(const uint64_t* t, int64_t len, uint64_t huella, const uint64_t* claves,
                             const uint64_t* lo, const uint64_t* hi, uint64_t* const* dirs, int64_t n) {
    if (t == NULL || len < 4 || t[0] != OSIR_TABLA_MAGIA || t[1] != OSIR_TABLA_VERSION || t[2] != huella) {
        return -1;
    }
    uint64_t m = t[3];
    if (m > (uint64_t)(len - 4) / 2 || (uint64_t)len != 4 + 2 * m) {
        return -1;
    }
    unsigned char* visto = n > 0 ? (unsigned char*)calloc((size_t)n, 1) : NULL;
    if (n > 0 && visto == NULL) {
        return -1;
    }
    // Primero se comprueba todo; después se escribe.
    for (uint64_t i = 0; i < m; ++i) {
        uint64_t clave = t[4 + 2 * i], v = t[5 + 2 * i];
        for (int64_t j = 0; j < n; ++j) {
            if (claves[j] != clave) {
                continue;
            }
            if (visto[j] || v < lo[j] || v > hi[j]) {
                free(visto);
                return -1;
            }
            visto[j] = 1;
            break;
        }
    }
    int64_t aplicados = 0;
    for (uint64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            if (claves[j] == t[4 + 2 * i]) {
                __atomic_store_n(dirs[j], t[5 + 2 * i], __ATOMIC_RELAXED);
                ++aplicados;
                break;
            }
        }
    }
    free(visto);
    return aplicados;
}

// Escribe la tabla activa en `o` si caben los 4 + 2n valores; devuelve cuántos hacen falta.
int64_t osir_rt_tabla_exportar(uint64_t* o, int64_t cap, uint64_t huella, const uint64_t* claves,
                               uint64_t* const* dirs, int64_t n) {
    int64_t need = 4 + 2 * n;
    if (o != NULL && cap >= need) {
        o[0] = OSIR_TABLA_MAGIA;
        o[1] = OSIR_TABLA_VERSION;
        o[2] = huella;
        o[3] = (uint64_t)n;
        for (int64_t j = 0; j < n; ++j) {
            o[4 + 2 * j] = claves[j];
            o[5 + 2 * j] = __atomic_load_n(dirs[j], __ATOMIC_RELAXED);
        }
    }
    return need;
}

// ---------------------------------------------------------------------------
// `variant` (hoja de ruta, punto 12): consultas de la máquina y ramas elegidas
// ---------------------------------------------------------------------------
// osir_rt_env(q) da el valor de `env.<q>` (0 mem_available, 1 mem_total, 2 cpu_threads,
// 3 cache_l2_bytes, 4 gpu, 5 gpu_memory_bytes, 6 gpu_free_bytes, 7 gpu_unified). Manda, por este orden: lo que fije la aplicación con
// osir_rt_env_fijar, la variable OSIR_ENV_<CONSULTA> (por ejemplo OSIR_ENV_MEM_AVAILABLE),
// el límite del contenedor (cgroup v2 en Linux: memory.max y cpu.max) y el sistema
// operativo. Lo que no se sabe leer vale 0. Las variables y las consultas que no cambian
// (todas menos mem_available y gpu_free_bytes) se leen una vez por proceso; mem_available se pide al
// sistema en cada evaluación.

#include <stdio.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

enum { OSIR_ENV_COUNT = 8 };
static uint64_t osir_env_fijado[OSIR_ENV_COUNT] = {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX,
                                                  UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};

// Fija (o con UINT64_MAX, quita) el valor de una consulta: el presupuesto de la aplicación.
void osir_rt_env_fijar(int32_t q, uint64_t v) {
    if (q >= 0 && q < OSIR_ENV_COUNT) {
        __atomic_store_n(&osir_env_fijado[q], v, __ATOMIC_RELAXED);
    }
}

#if defined(__linux__)
static uint64_t osir_leer_u64(const char* ruta, int* ok) {
    FILE* f = fopen(ruta, "r");
    *ok = 0;
    if (f == NULL) {
        return 0;
    }
    char buf[64] = {0};
    if (fgets(buf, sizeof buf, f) != NULL && buf[0] >= '0' && buf[0] <= '9') {
        *ok = 1;
    }
    fclose(f);
    return *ok ? strtoull(buf, NULL, 10) : 0;
}

static uint64_t osir_meminfo(const char* clave) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (f == NULL) {
        return 0;
    }
    char linea[256];
    uint64_t v = 0;
    size_t n = strlen(clave);
    while (fgets(linea, sizeof linea, f) != NULL) {
        if (strncmp(linea, clave, n) == 0 && linea[n] == ':') {
            v = strtoull(linea + n + 1, NULL, 10) * 1024;
            break;
        }
    }
    fclose(f);
    return v;
}
#endif

static uint64_t osir_env_sistema(int32_t q) {
#if defined(__APPLE__)
    if (q == 0) {
        vm_statistics64_data_t vm;
        mach_msg_type_number_t cuenta = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cuenta) != KERN_SUCCESS) {
            return 0;
        }
        return ((uint64_t)vm.free_count + vm.inactive_count + vm.purgeable_count) * (uint64_t)vm_page_size;
    }
    if (q == 1 || q == 3) {
        uint64_t v = 0;
        size_t len = sizeof v;
        const char* nombre = q == 1 ? "hw.memsize" : "hw.perflevel0.l2cachesize";
        if (sysctlbyname(nombre, &v, &len, NULL, 0) != 0 && q == 3) {
            len = sizeof v;
            if (sysctlbyname("hw.l2cachesize", &v, &len, NULL, 0) != 0) {
                return 0;
            }
        }
        return v;
    }
#elif defined(__linux__)
    if (q == 0 || q == 1) {
        uint64_t v = q == 0 ? osir_meminfo("MemAvailable") : osir_meminfo("MemTotal");
        int ok_max = 0, ok_cur = 0;
        uint64_t max = osir_leer_u64("/sys/fs/cgroup/memory.max", &ok_max);
        if (ok_max) {
            uint64_t usado = osir_leer_u64("/sys/fs/cgroup/memory.current", &ok_cur);
            uint64_t lim = q == 1 ? max : (ok_cur && usado < max ? max - usado : 0);
            if (lim < v) {
                v = lim;
            }
        }
        return v;
    }
    if (q == 2) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        uint64_t v = n > 0 ? (uint64_t)n : 1;
        FILE* f = fopen("/sys/fs/cgroup/cpu.max", "r");
        if (f != NULL) {
            char cuota[32] = {0};
            unsigned long long periodo = 0;
            if (fscanf(f, "%31s %llu", cuota, &periodo) == 2 && cuota[0] >= '0' && cuota[0] <= '9' && periodo > 0) {
                uint64_t lim = (strtoull(cuota, NULL, 10) + periodo - 1) / periodo;
                if (lim >= 1 && lim < v) {
                    v = lim;
                }
            }
            fclose(f);
        }
        return v;
    }
#if defined(_SC_LEVEL2_CACHE_SIZE)
    if (q == 3) {
        long v = sysconf(_SC_LEVEL2_CACHE_SIZE);
        return v > 0 ? (uint64_t)v : 0;
    }
#endif
#endif
    if (q == 2) {
        long v = sysconf(_SC_NPROCESSORS_ONLN);
        return v > 0 ? (uint64_t)v : 1;
    }
    return 0;
}

// Valor leído una vez, más 1 (0: aún no leído). Dos hilos pueden leerlo a la vez: leen
// lo mismo.
static uint64_t osir_env_variable[OSIR_ENV_COUNT];
static uint64_t osir_env_fijo[OSIR_ENV_COUNT];
// Última lectura de mem_available y cuándo (unidades de `osir_reloj`; 0: nunca).
static uint64_t osir_env_mem_v, osir_env_mem_t;

#if defined(__APPLE__)
#include <mach/mach_time.h>
// Reloj monótono barato para el refresco de mem_available. En macOS,
// `mach_approximate_time` lee el valor que el sistema guarda en cada cambio de
// contexto: 1,9 ns frente a 17,5 ns de `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` en el
// M4, con hasta ~1 ms de retraso (docs/07 §5.36), como CLOCK_MONOTONIC_COARSE en Linux.
// Va en tics de `mach_absolute_time`; `osir_reloj_10ms` da cuántos son 10 ms.
static uint64_t osir_reloj(void) {
    return mach_approximate_time();
}

static uint64_t osir_reloj_10ms(void) {
    mach_timebase_info_data_t tb;
    if (mach_timebase_info(&tb) != KERN_SUCCESS || tb.numer == 0) {
        return 10000000;
    }
    uint64_t v = 10000000ull * tb.denom / tb.numer;
    return v > 0 ? v : 1;
}
#else
static uint64_t osir_reloj(void) {
#if defined(CLOCK_MONOTONIC_COARSE)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
#endif
}

static uint64_t osir_reloj_10ms(void) {
    return 10000000;
}
#endif

// 10 ms en unidades de `osir_reloj` (0: aún sin calcular).
static uint64_t osir_env_mem_ventana;

// --target=auto enlaza la sonda. El runtime CPU funciona sin Metal ni CUDA.
__attribute__((weak)) uint64_t osir_rt_gpu_query(int32_t q) {
    (void)q;
    return 0;
}

static uint64_t osir_env_read(int32_t q) {
    static const char* const nombres[OSIR_ENV_COUNT] = {"OSIR_ENV_MEM_AVAILABLE", "OSIR_ENV_MEM_TOTAL", "OSIR_ENV_CPU_THREADS",
                                           "OSIR_ENV_CACHE_L2_BYTES", "OSIR_ENV_GPU", "OSIR_ENV_GPU_MEMORY_BYTES",
                                           "OSIR_ENV_GPU_FREE_BYTES", "OSIR_ENV_GPU_UNIFIED"};
    if (q < 0 || q >= OSIR_ENV_COUNT) {
        return 0;
    }
    // La variable de entorno, leída una vez: su valor más 1, o UINT64_MAX si no está.
    uint64_t var = __atomic_load_n(&osir_env_variable[q], __ATOMIC_RELAXED);
    if (var == 0) {
        const char* e = getenv(nombres[q]);
        var = e != NULL && e[0] >= '0' && e[0] <= '9' ? strtoull(e, NULL, 10) + 1 : UINT64_MAX;
        if (var == 0) {
            var = UINT64_MAX;
        }
        __atomic_store_n(&osir_env_variable[q], var, __ATOMIC_RELAXED);
    }
    if (var != UINT64_MAX) {
        return var - 1;
    }
    if (q == 6) return osir_rt_gpu_query(q);
    if (q == 0) {
        // Pedirla al sistema cuesta del orden de un microsegundo: se refresca como mucho
        // cada 10 ms. Si otro hilo ve `t` sin ver aún la ventana (orden relajado), lee
        // la ventana 0 y refresca una vez de más: es inofensivo.
        uint64_t ahora = osir_reloj() | 1;
        uint64_t t = __atomic_load_n(&osir_env_mem_t, __ATOMIC_RELAXED);
        if (t != 0 && ahora - t < __atomic_load_n(&osir_env_mem_ventana, __ATOMIC_RELAXED)) {
            return __atomic_load_n(&osir_env_mem_v, __ATOMIC_RELAXED);
        }
        if (t == 0) {
            __atomic_store_n(&osir_env_mem_ventana, osir_reloj_10ms(), __ATOMIC_RELAXED);
        }
        uint64_t v = osir_env_sistema(0);
        __atomic_store_n(&osir_env_mem_v, v, __ATOMIC_RELAXED);
        __atomic_store_n(&osir_env_mem_t, ahora, __ATOMIC_RELAXED);
        return v;
    }
    uint64_t c = __atomic_load_n(&osir_env_fijo[q], __ATOMIC_RELAXED);
    if (c == 0) {
        c = (q >= 4 ? osir_rt_gpu_query(q) : osir_env_sistema(q)) + 1;
        __atomic_store_n(&osir_env_fijo[q], c, __ATOMIC_RELAXED);
    }
    return c - 1;
}

// En las consultas estables, la misma ranura sirve para el valor resuelto
// y el presupuesto de la aplicación. No pisar un presupuesto publicado
// durante la consulta. Al quitarlo se vuelve a leer la caché del proceso.
// Separar esta ruta evita reservar pila para las sondas en cada llamada.
__attribute__((noinline)) static uint64_t osir_env_resolve(int32_t q) {
    uint64_t value = osir_env_read(q);
    if (q != 0 && q != 6) { // mem_available y gpu_free_bytes pueden variar
        uint64_t expected = UINT64_MAX;
        __atomic_compare_exchange_n(&osir_env_fijado[q], &expected, value, 0,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    }
    return value;
}

uint64_t osir_rt_env(int32_t q) {
    if ((unsigned)q >= OSIR_ENV_COUNT) return 0;
    uint64_t value = __atomic_load_n(&osir_env_fijado[q], __ATOMIC_RELAXED);
    return value != UINT64_MAX ? value : osir_env_resolve(q);
}

// En modo automático cambia el número de trabajadores, nunca las fronteras
// ni los índices de partición. par_compact los reutiliza en su segunda pasada.
typedef struct {
    osir_part_worker_t worker;
    uint64_t bucket, calls, limit;
    double costs[3];
} osir_cpu_profile;

static osir_cpu_profile cpu_profiles[64];
static atomic_flag cpu_profiling = ATOMIC_FLAG_INIT;

static uint64_t osir_cpu_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

int64_t osir_rt_auto_parts(int64_t total, int64_t threads, int64_t grain,
                           osir_part_worker_t worker, void *ctx) {
    if (osir_rt_antes_cpu) osir_rt_antes_cpu();
    if (threads <= 1 || total <= 1 || total / 2 < grain)
        return osir_parts(total, threads, grain, worker, ctx, 1);
    uint64_t available = osir_rt_env(2);
    int64_t limit = threads > OSIR_MAX_PARTS ? OSIR_MAX_PARTS : threads;
    if (available && available < (uint64_t)limit) limit = (int64_t)available;
    int64_t useful = total / (grain > 0 ? grain : 1);
    if (limit > useful) limit = useful;
    if (limit <= 1 || atomic_flag_test_and_set_explicit(&cpu_profiling, memory_order_acquire))
        return osir_parts(total, threads, grain, worker, ctx, limit);
    uint64_t bucket = 0;
    for (uint64_t n = total; n > 1; n >>= 1) ++bucket;
    uint64_t hash = (uint64_t)(uintptr_t)worker * UINT64_C(11400714819323198485);
    osir_cpu_profile *p = &cpu_profiles[(hash >> 58) ^ bucket];
    if (p->worker != worker || p->bucket != bucket || p->limit != (uint64_t)limit) {
        memset(p, 0, sizeof(*p));
        p->worker = worker;
        p->bucket = bucket;
        p->limit = limit;
    }
    int64_t choices[3] = {limit, (limit+1)/2, 1};
    // No serializar lotes grandes para calibrar. Tras el arranque se alternan
    // muestras reales, sin repetir nunca un efecto del programa.
    int count = limit > 2 && total < 65536 && grain >= 4096 ? 3 : 2;
    uint64_t round = p->calls++ % 64;
    int pick = 0;
    if (round > 0 && round <= (uint64_t)count) pick = (int)round - 1;
    else for (int i=1; i<count; ++i)
        if (p->costs[i] > 0 && p->costs[i] < p->costs[pick]) pick = i;
    uint64_t start = osir_cpu_now();
    int64_t parts = osir_parts(total, threads, grain, worker, ctx, choices[pick]);
    double cost = (double)(osir_cpu_now() - start) / total;
    if (round != 0) p->costs[pick] = p->costs[pick] ? 0.75*p->costs[pick] + 0.25*cost : cost;
    atomic_flag_clear_explicit(&cpu_profiling, memory_order_release);
    return parts;
}

// ---------------------------------------------------------------------------
// Arena scratch reutilizable sin bloqueos (para GEMM, atención fusionada y pack)
// ---------------------------------------------------------------------------
// Evita `malloc`/`calloc`/`free` y fallos de página repetidos en cada llamada.
#define OSIR_SCRATCH_SLOTS 32
#define OSIR_SCRATCH_MAX (128u * 1024u * 1024u)

// Cada ranura ocupa su propia línea de caché para evitar falso compartido entre núcleos.
typedef struct {
    _Alignas(OSIR_CACHELINE) atomic_flag in_use;
    _Atomic uintptr_t ptr;
    _Atomic size_t cap;
} osir_scratch_slot_t;

static _Alignas(OSIR_CACHELINE) osir_scratch_slot_t g_scratch[OSIR_SCRATCH_SLOTS];

void* osir_rt_scratch_alloc(int64_t bytes) {
    size_t need = bytes <= 0 ? 64u : (size_t)bytes;
    if (need > OSIR_SCRATCH_MAX) {
        return malloc(need);
    }
    need = (need + 63u) & ~(size_t)63u;
    size_t max_cap = need < 16384u ? 65536u : need * 4u;
    // Pasada 1: reutilizar una ranura ya reservada de tamaño ajustado.
    for (int i = 0; i < OSIR_SCRATCH_SLOTS; ++i) {
        size_t cap = atomic_load_explicit(&g_scratch[i].cap, memory_order_acquire);
        if (cap >= need && cap <= max_cap &&
            !atomic_flag_test_and_set_explicit(&g_scratch[i].in_use, memory_order_acquire)) {
            cap = atomic_load_explicit(&g_scratch[i].cap, memory_order_relaxed);
            uintptr_t p = atomic_load_explicit(&g_scratch[i].ptr, memory_order_relaxed);
            if (cap >= need && p != 0) {
                return (void*)p;
            }
            atomic_flag_clear_explicit(&g_scratch[i].in_use, memory_order_release);
        }
    }
    // Pasada 2: reclamar la primera ranura libre y hacerla crecer si hace falta.
    for (int i = 0; i < OSIR_SCRATCH_SLOTS; ++i) {
        if (!atomic_flag_test_and_set_explicit(&g_scratch[i].in_use, memory_order_acquire)) {
            size_t cap = atomic_load_explicit(&g_scratch[i].cap, memory_order_relaxed);
            uintptr_t old_p = atomic_load_explicit(&g_scratch[i].ptr, memory_order_relaxed);
            if (cap >= need && old_p != 0) {
                return (void*)old_p;
            }
            void* p = NULL;
            if (posix_memalign(&p, 64, need) != 0 || p == NULL) {
                atomic_flag_clear_explicit(&g_scratch[i].in_use, memory_order_release);
                return NULL;
            }
            if (old_p != 0) {
                free((void*)old_p);
            }
            atomic_store_explicit(&g_scratch[i].ptr, (uintptr_t)p, memory_order_release);
            atomic_store_explicit(&g_scratch[i].cap, need, memory_order_release);
            return p;
        }
    }
    return malloc(need);
}

void osir_rt_scratch_free(void* p) {
    if (p == NULL) {
        return;
    }
    uintptr_t addr = (uintptr_t)p;
    for (int i = 0; i < OSIR_SCRATCH_SLOTS; ++i) {
        if (atomic_load_explicit(&g_scratch[i].ptr, memory_order_acquire) == addr) {
            atomic_flag_clear_explicit(&g_scratch[i].in_use, memory_order_release);
            return;
        }
    }
    free(p);
}

// Productores independientes de longitud variable. Solo el llamador escribe
// en los destinos finales, una vez conocidas las longitudes del lote.
#define OSIR_PACK_MAX_SLOTS 256
typedef uint64_t (*osir_pack_fn)(const uint8_t *, int64_t, void *, int64_t, uint8_t *, int64_t);
typedef struct {
    const uint8_t *src;
    // Cada tabla: entries elementos de entry_bytes bytes, en tab_stride bytes (múltiplo de 64).
    uint64_t n, first, block, entries, entry_bytes, tab_stride, stride;
    uint8_t *tables;
    uint8_t *bytes;
    uint64_t sizes[OSIR_PACK_MAX_SLOTS];
    atomic_int next;
    int count;
    osir_pack_fn produce;
    int written; // El productor define [0,size) sin leer el destino.
} osir_pack_ctx;

static void osir_pack_one(int64_t lo, int64_t hi, int64_t i, void *ctx) {
    (void)lo;
    (void)hi;
    osir_pack_ctx *p = (osir_pack_ctx *)ctx;
    uint8_t *table = p->tables + (uint64_t)i*p->tab_stride;
    for (;;) {
        int j = atomic_fetch_add_explicit(&p->next, 1, memory_order_relaxed);
        if (j >= p->count) return;
        uint64_t off = (p->first + j)*p->block;
        uint64_t len = p->n - off;
        if (len > p->block) len = p->block;
        uint8_t *buf = p->bytes + j*p->stride;
        memset(table, 0, p->entries*p->entry_bytes);
        if (!p->written) memset(buf, 0, p->stride);
        p->sizes[j] = p->produce(off ? p->src + off : p->src, len, table, p->entries, buf, p->stride);
    }
}

typedef struct {
    const uint8_t *scratch;
    uint8_t *out;
    const uint64_t *sizes;
    const uint64_t *starts;
    uint64_t stride;
    int count;
    atomic_int next;
} osir_pack_copy_ctx;

static void osir_pack_copy(int64_t lo, int64_t hi, int64_t i, void *ctx) {
    (void)lo;
    (void)hi;
    (void)i;
    osir_pack_copy_ctx *c = (osir_pack_copy_ctx *)ctx;
    for (;;) {
        int j = atomic_fetch_add_explicit(&c->next, 1, memory_order_relaxed);
        if (j >= c->count) return;
        uint64_t size = c->sizes[j];
        if (size) memcpy(c->out + c->starts[j], c->scratch + (uint64_t)j * c->stride, size);
    }
}

static uint64_t osir_pack(const uint8_t *src, uint64_t n, uint64_t *starts, uint64_t nb,
                      uint8_t *out, uint64_t cap, uint64_t count, uint64_t block,
                      uint64_t entries, uint64_t entry_bytes, uint64_t stride, int64_t threads,
                      osir_pack_fn produce, int written) {
    if (!count) return 0;
    // region.split permite cortar justo al final. Verificar sin multiplicar.
    if (count > nb || count-1 > n/block) __builtin_trap();
    uint64_t limit = osir_rt_env(2);
    if (limit && limit < (uint64_t)threads) threads = (int64_t)limit;
    if (threads > OSIR_MAX_PARTS) threads = OSIR_MAX_PARTS;
    uint64_t slots = count < OSIR_PACK_MAX_SLOTS ? count : OSIR_PACK_MAX_SLOTS;
    if (threads == 1) slots = 1;
    // Acotar la memoria temporal usando OSIR_SCRATCH_MAX (128 MiB) para habilitar lotes mayores en paralelo.
    uint64_t tab_stride = (entries*entry_bytes + 63) & ~(uint64_t)63;
    uint64_t tab_bytes = (uint64_t)threads * tab_stride;
    uint64_t avail = OSIR_SCRATCH_MAX > tab_bytes ? OSIR_SCRATCH_MAX - tab_bytes : stride;
    uint64_t max_slots = avail / stride;
    if (max_slots < 1) max_slots = 1;
    if (slots > max_slots) slots = max_slots;
    osir_pack_ctx p;
    p.src = src;
    p.n = n;
    p.block = block;
    p.entries = entries;
    p.entry_bytes = entry_bytes;
    p.tab_stride = tab_stride;
    p.stride = stride;
    p.produce = produce;
    p.written = written;
    // El compilador limita ambos temporales a 2^20 elementos. Reducir el
    // lote hasta poder reservarlo o fallar igual que region.alloc.
    while (slots) {
        if ((uint64_t)threads > slots) threads = (int64_t)slots;
        p.tables = (uint8_t *)osir_rt_scratch_alloc((int64_t)((uint64_t)threads*tab_stride));
        p.bytes = (uint8_t *)osir_rt_scratch_alloc((int64_t)(slots*stride));
        if (p.tables && p.bytes) break;
        osir_rt_scratch_free(p.tables);
        osir_rt_scratch_free(p.bytes);
        slots /= 2;
    }
    if (!slots) __builtin_trap();
    uint64_t pos = 0;
    for (p.first = 0; p.first < count; ) {
        uint64_t batch = count - p.first;
        if (batch > slots) batch = slots;
        p.count = (int)batch;
        atomic_init(&p.next, 0);
        int64_t jobs = batch < (uint64_t)threads ? (int64_t)batch : threads;
        osir_dispatch(jobs, 1, jobs, jobs, osir_pack_one, &p);
        uint64_t batch_bytes = 0;
        for (uint64_t j = 0; j < batch; ++j) {
            uint64_t size = p.sizes[j];
            if (size > stride || size > cap-pos) __builtin_trap();
            starts[p.first+j] = pos;
            pos += size;
            batch_bytes += size;
        }
        if (batch >= 4 && jobs > 1 && batch_bytes >= 65536) {
            osir_pack_copy_ctx copy_ctx;
            copy_ctx.scratch = p.bytes;
            copy_ctx.out = out;
            copy_ctx.sizes = p.sizes;
            copy_ctx.starts = starts + p.first;
            copy_ctx.stride = stride;
            copy_ctx.count = (int)batch;
            atomic_init(&copy_ctx.next, 0);
            osir_dispatch(jobs, 1, jobs, jobs, osir_pack_copy, &copy_ctx);
        } else {
            for (uint64_t j = 0; j < batch; ++j) {
                uint64_t size = p.sizes[j];
                if (size) memcpy(out + starts[p.first+j], p.bytes + j*stride, size);
            }
        }
        p.first += batch;
    }
    osir_rt_scratch_free(p.tables);
    osir_rt_scratch_free(p.bytes);
    if (getenv("OSIR_TRACE_DEVICES"))
        fprintf(stderr, "osir pack cpu blocks=%llu slots=%llu\n", (unsigned long long)count, (unsigned long long)slots);
    return pos;
}

// ABI original. El destino se entrega a cero si no hay prueba de escritura.
uint64_t osir_rt_pack(const uint8_t *src, uint64_t n, uint64_t *starts, uint64_t nb,
                      uint8_t *out, uint64_t cap, uint64_t count, uint64_t block,
                      uint64_t entries, uint64_t entry_bytes, uint64_t stride, int64_t threads,
                      osir_pack_fn produce) {
    return osir_pack(src,n,starts,nb,out,cap,count,block,entries,entry_bytes,stride,threads,produce,0);
}

// Private storage for verified, independent variable-length producers.
// The caller always sees the original u64 offsets and contiguous byte stream.
enum { OSIR_LAYOUT_AUTO = 1, OSIR_COMPRESS_AUTO = 2, OSIR_PACK_WRITTEN = 1u << 30 };
typedef struct {
    osir_pack_ctx p;
    // Logical block -> physical slot, and slot -> first logical occurrence.
    uint8_t slot[OSIR_PACK_MAX_SLOTS], source[OSIR_PACK_MAX_SLOTS];
    uint64_t offsets[OSIR_PACK_MAX_SLOTS];
    int distinct, run;
    const uint64_t *starts;
    uint8_t *dst;
} osir_block_batch;

// A discriminator, never an equality test. Collisions can only miss savings.
// Read within the block even on unaligned addresses and for tiny blocks.
static unsigned osir_block_bucket(const uint8_t *s, uint64_t n) {
    uint32_t v = s[0] + 257u * s[n / 2] + 65537u * s[n - 1];
    if (n >= 8) {
        uint32_t x, y;
        memcpy(&x, s, 4);
        memcpy(&y, s + n - 4, 4);
        v ^= x * 0x85ebca6bu + y;
    }
    return (v * 2654435761u) >> 24;
}

static void osir_block_index(osir_block_batch *b, int compress) {
    osir_pack_ctx *p = &b->p;
    _Static_assert(OSIR_PACK_MAX_SLOTS <= 256, "block slot indices use one byte");
    int16_t buckets[256];
    if (compress) memset(buckets, 0xff, sizeof(buckets));
    int distinct = 0;
    for (int j = 0; j < p->count; ++j) {
        uint64_t off = (p->first + j) * p->block;
        // A shorter tail is unique even if it matches a full block's prefix.
        if (compress && p->n - off >= p->block) {
            const uint8_t *src = p->src + off;
            unsigned h = osir_block_bucket(src, p->block);
            int k = buckets[h];
            if (k >= 0 && !memcmp(src, p->src + (p->first + b->source[k]) * p->block, p->block)) {
                b->slot[j] = (uint8_t)k;
                continue;
            }
            buckets[h] = (int16_t)distinct;
        }
        b->source[distinct] = (uint8_t)j;
        b->slot[j] = (uint8_t)distinct++;
    }
    b->distinct = distinct;
}

static void osir_block_produce(int64_t lo, int64_t hi, int64_t i, void *ctx) {
    (void)lo;
    (void)hi;
    osir_block_batch *b = ctx;
    osir_pack_ctx *p = &b->p;
    uint8_t *table = p->tables + i * p->tab_stride;
    for (;;) {
        int begin = atomic_fetch_add_explicit(&p->next, b->run, memory_order_relaxed);
        if (begin >= b->distinct) return;
        // Each run owns [begin*stride,end*stride). Slide the next buffer
        // over the unused suffix only. The producer always sees full capacity.
        uint64_t cursor = begin * p->stride;
        for (int k = begin; k < begin + b->run && k < b->distinct; ++k) {
            uint64_t off = (p->first + b->source[k]) * p->block;
            uint64_t len = p->n - off;
            if (len > p->block) len = p->block;
            uint8_t *buf = p->bytes + cursor;
            memset(table, 0, p->entries * p->entry_bytes);
            if (!p->written) memset(buf, 0, p->stride);
            uint64_t size = p->produce(off ? p->src + off : p->src, len, table, p->entries, buf, p->stride);
            if (size > p->stride) __builtin_trap();
            b->offsets[k] = cursor;
            p->sizes[k] = size;
            cursor += size;
        }
    }
}

static void osir_block_copy(int64_t lo, int64_t hi, int64_t i, void *ctx) {
    (void)lo;
    (void)hi;
    (void)i;
    osir_block_batch *b = ctx;
    osir_pack_ctx *p = &b->p;
    int step = b->distinct == p->count ? b->run : 1;
    for (;;) {
        int j = atomic_fetch_add_explicit(&p->next, step, memory_order_relaxed);
        if (j >= p->count) return;
        int k = b->slot[j];
        uint64_t size = p->sizes[k];
        // Without references the run is contiguous in both representations.
        for (int t = 1; t < step && j + t < p->count; ++t) size += p->sizes[k+t];
        if (size) memcpy(b->dst + b->starts[j], p->bytes + b->offsets[k], size);
    }
}

// Memory-first policy: keep only profitable encodings. Each allocation
// contains its own index and compressed bytes. No raw input, caller pointer
// or hidden uncompressed key. A single budget is shared by all workers.
typedef struct compressed_entry {
    struct compressed_entry *newer, *older;
    uint64_t id, bytes, count, size;
    uint64_t starts[];
} compressed_entry;

static pthread_mutex_t compressed_mutex = PTHREAD_MUTEX_INITIALIZER;
static compressed_entry *compressed_newest, *compressed_oldest;
static uint64_t compressed_used, compressed_count, compressed_sequence;
static uint64_t compressed_limit = UINT64_MAX;
static _Thread_local uint64_t compressed_last;

static void compressed_unlink(compressed_entry *e) {
    if (e->newer) e->newer->older = e->older;
    else compressed_newest = e->older;
    if (e->older) e->older->newer = e->newer;
    else compressed_oldest = e->newer;
}

static void compressed_front(compressed_entry *e) {
    e->older = compressed_newest;
    e->newer = NULL;
    if (compressed_newest) compressed_newest->newer = e;
    else compressed_oldest = e;
    compressed_newest = e;
}

static void compressed_release(compressed_entry *e) {
    compressed_unlink(e);
    compressed_used -= e->bytes;
    --compressed_count;
    free(e);
}

static void compressed_fit(uint64_t bytes) {
    while (compressed_used > bytes) compressed_release(compressed_oldest);
}

static void compressed_store(uint64_t budget, uint64_t input, const uint64_t *starts,
                             uint64_t count, const uint8_t *out, uint64_t size) {
    pthread_mutex_lock(&compressed_mutex);
    if (budget > compressed_limit) budget = compressed_limit;
    compressed_fit(budget);
    if (compressed_sequence == UINT64_MAX || !count || !size ||
        budget <= sizeof(compressed_entry) ||
        count > (budget - sizeof(compressed_entry)) / sizeof(uint64_t)) goto done;
    uint64_t header = sizeof(compressed_entry) + count * sizeof(uint64_t);
    if (size > budget - header || size + header >= input) goto done;
    uint64_t total = header + size;
    // Evict before allocating. Never hold two budgets during replacement.
    compressed_fit(budget - total);
    compressed_entry *e = malloc(total);
    if (!e) goto done;
    e->id = ++compressed_sequence;
    e->bytes = total;
    e->count = count;
    e->size = size;
    memcpy(e->starts, starts, count * sizeof(uint64_t));
    memcpy(e->starts + count, out, size);
    compressed_front(e);
    compressed_used += total;
    ++compressed_count;
    compressed_last = e->id;
done:
    pthread_mutex_unlock(&compressed_mutex);
}

uint64_t osir_rt_compressed_last(void) {
    uint64_t id = compressed_last;
    compressed_last = 0;
    return id;
}

void osir_rt_compressed_limit(uint64_t bytes) {
    pthread_mutex_lock(&compressed_mutex);
    compressed_limit = bytes;
    compressed_fit(bytes);
    pthread_mutex_unlock(&compressed_mutex);
}

uint64_t osir_rt_compressed_bytes(void) {
    pthread_mutex_lock(&compressed_mutex);
    uint64_t bytes = compressed_used;
    pthread_mutex_unlock(&compressed_mutex);
    return bytes;
}

uint64_t osir_rt_compressed_entries(void) {
    pthread_mutex_lock(&compressed_mutex);
    uint64_t count = compressed_count;
    pthread_mutex_unlock(&compressed_mutex);
    return count;
}

void osir_rt_compressed_drop(uint64_t id) {
    pthread_mutex_lock(&compressed_mutex);
    for (compressed_entry *e = compressed_newest; e; e = e->older) {
        if (e->id != id) continue;
        compressed_release(e);
        break;
    }
    pthread_mutex_unlock(&compressed_mutex);
}

uint64_t osir_rt_compressed_block(uint64_t id, uint64_t block, uint8_t *dst, uint64_t capacity) {
    uint64_t result = UINT64_MAX;
    pthread_mutex_lock(&compressed_mutex);
    for (compressed_entry *e = compressed_newest; e; e = e->older) {
        if (e->id != id) continue;
        if (block >= e->count) break;
        uint64_t begin = e->starts[block];
        uint64_t end = block + 1 == e->count ? e->size : e->starts[block + 1];
        if (begin > end || end > e->size || end - begin > capacity || (begin != end && !dst)) break;
        result = end - begin;
        if (result) memcpy(dst, (const uint8_t *)(e->starts + e->count) + begin, result);
        compressed_unlink(e);
        compressed_front(e);
        break;
    }
    pthread_mutex_unlock(&compressed_mutex);
    return result;
}

static void __attribute__((destructor)) compressed_cleanup(void) {
    pthread_mutex_lock(&compressed_mutex);
    compressed_fit(0);
    pthread_mutex_unlock(&compressed_mutex);
}

// One completed encoding per calling thread and runtime. The key contains
// only static producer code, shape and exact input bytes. No caller buffer
// may be borrowed past the return of a pack call.
typedef struct {
    osir_pack_fn produce;
    uint64_t n, count, block, entries, entry_bytes, stride, size, bytes;
    uint8_t data[];
} osir_encoding;

static pthread_once_t encoding_once = PTHREAD_ONCE_INIT;
static pthread_key_t encoding_key;
static int encoding_ready;

static void osir_encoding_init(void) {
    encoding_ready = pthread_key_create(&encoding_key, free) == 0;
}

static void encoding_trim(void) {
    pthread_once(&encoding_once, osir_encoding_init);
    if (!encoding_ready) return;
    void *old = pthread_getspecific(encoding_key);
    if (old && pthread_setspecific(encoding_key, NULL) == 0) free(old);
}

void osir_rt_compressed_trim(void) {
    compressed_cleanup();
    compressed_last = 0;
    encoding_trim();
}

uint64_t osir_rt_pack_auto(const uint8_t *src, uint64_t n, uint64_t *starts, uint64_t nb,
                           uint8_t *out, uint64_t cap, uint64_t count, uint64_t block,
                           uint64_t entries, uint64_t entry_bytes, uint64_t stride, int64_t threads,
                           osir_pack_fn produce, uint32_t mode) {
    const uint32_t handles = 1u << 29;
    const uint32_t written = mode & OSIR_PACK_WRITTEN;
    mode &= ~OSIR_PACK_WRITTEN;
    if (mode & handles) compressed_last = 0;
    if (!count) return 0;
    if (!block || !stride || !entries || !entry_bytes || threads < 1 ||
        count > nb || count - 1 > n / block || stride > OSIR_SCRATCH_MAX / 2 ||
        entries > OSIR_SCRATCH_MAX / 2 / entry_bytes) __builtin_trap();
    uint64_t limit = osir_rt_env(2);
    if (limit && limit < (uint64_t)threads) threads = (int64_t)limit;
    if (threads > OSIR_MAX_PARTS) threads = OSIR_MAX_PARTS;
    // Low bits are the existing layout/dictionary policies. A nonzero
    // high field is a retention budget in bytes, including metadata.
    uint64_t budget = (mode & ~handles) >> 2;
    if (budget) {
        if (budget > 64u * 1024u * 1024u) __builtin_trap();
        if (mode & handles) {
            uint64_t used = count <= n / block ? count * block : n;
            uint64_t size = osir_rt_pack_auto(src,n,starts,nb,out,cap,count,block,
                                             entries,entry_bytes,stride,threads,produce,(mode & 3) | written);
            compressed_last = 0;
            compressed_store(budget, used, starts, count, out, size);
            return size;
        }
        pthread_once(&encoding_once, osir_encoding_init);
        osir_encoding *last = encoding_ready ? pthread_getspecific(encoding_key) : NULL;
        if (last && last->bytes > budget) {
            encoding_trim();
            last = NULL;
        }
        // Never read a suffix outside the declared number of blocks.
        uint64_t used = count <= n / block ? count * block : n;
        uint64_t room = budget > sizeof(osir_encoding) ? budget - sizeof(osir_encoding) : 0;
        if (encoding_ready && used && used <= room && count <= (room - used) / sizeof(uint64_t)) {
            uint64_t index = count * sizeof(uint64_t);
            if (last && last->produce == produce && last->n == n && last->count == count &&
                last->block == block && last->entries == entries && last->entry_bytes == entry_bytes &&
                last->stride == stride && !memcmp(last->data, src, used)) {
                if (last->size > cap) __builtin_trap();
                memcpy(starts, last->data + used, index);
                if (last->size) memcpy(out, last->data + used + index, last->size);
                return last->size;
            }
            uint64_t size = osir_rt_pack_auto(src,n,starts,nb,out,cap,count,block,
                                             entries,entry_bytes,stride,threads,produce,(mode & 3) | written);
            // Re-read TLS after the call. A nested producer may have filled it.
            encoding_trim();
            if (size <= room - used - index && !pthread_getspecific(encoding_key)) {
                uint64_t bytes = sizeof(osir_encoding) + used + index + size;
                osir_encoding *next = malloc(bytes);
                if (next) {
                    *next = (osir_encoding){produce,n,count,block,entries,entry_bytes,stride,size,bytes};
                    memcpy(next->data, src, used);
                    memcpy(next->data + used, starts, index);
                    if (size) memcpy(next->data + used + index, out, size);
                    if (pthread_setspecific(encoding_key, next)) free(next);
                }
            }
            return size;
        }
        mode &= 3;
    }
    if (threads < 2 || count < 2 || !mode)
        return osir_pack(src,n,starts,nb,out,cap,count,block,entries,entry_bytes,stride,threads,produce,written);

    osir_block_batch b;
    osir_pack_ctx *p = &b.p;
    p->src = src;
    p->n = n;
    p->block = block;
    p->entries = entries;
    p->entry_bytes = entry_bytes;
    p->tab_stride = (entries * entry_bytes + 63) & ~(uint64_t)63;
    p->stride = stride;
    p->produce = produce;
    p->written = written;
    b.dst = out;
    // The verified producer bounds each object independently. Limit the
    // total even for a small input and a very large private work table.
    uint64_t jobs = count < (uint64_t)threads ? count : (uint64_t)threads;
    while (jobs > 1 && jobs * (p->tab_stride + stride) > OSIR_SCRATCH_MAX) --jobs;
    uint64_t slots = (OSIR_SCRATCH_MAX - jobs * p->tab_stride) / stride;
    if (slots > OSIR_PACK_MAX_SLOTS) slots = OSIR_PACK_MAX_SLOTS;
    if (mode & OSIR_LAYOUT_AUTO) {
        uint64_t l2 = osir_rt_env(3);
        if (l2) {
            uint64_t window = l2 / stride;
            if (window < 4 * jobs) window = 4 * jobs;
            // Avoid an extra small batch for the last few slots near L2.
            if (window < slots) window = (window + jobs - 1) / jobs * jobs;
            if (window < slots) slots = window;
        }
    }
    const char *setting = getenv("OSIR_TRACE_PACK");
    int trace = setting && !strcmp(setting, "1");
    uint64_t pos = 0;
    for (p->first = 0; p->first < count;) {
        uint64_t batch = count - p->first;
        if (batch > slots) batch = slots;
        uint64_t t0 = trace ? osir_cpu_now() : 0;
        int workers;
        for (;;) {
            if (!batch) __builtin_trap();
            p->count = (int)batch;
            osir_block_index(&b, (mode & OSIR_COMPRESS_AUTO) != 0);
            workers = b.distinct < (int)jobs ? b.distinct : (int)jobs;
            p->tables = osir_rt_scratch_alloc(workers * p->tab_stride);
            p->bytes = osir_rt_scratch_alloc(b.distinct * stride);
            if (p->tables && p->bytes) break;
            osir_rt_scratch_free(p->tables);
            osir_rt_scratch_free(p->bytes);
            batch /= 2;
            slots = batch;
        }
        // Keep at least two independently scheduled runs per producer.
        b.run = 1;
        if (mode & OSIR_LAYOUT_AUTO) {
            while (b.run < 8 && 4 * b.run * workers <= b.distinct) b.run *= 2;
        }
        uint64_t t1 = trace ? osir_cpu_now() : 0;
        atomic_init(&p->next, 0);
        osir_dispatch(workers, 1, workers, workers, osir_block_produce, &b);
        uint64_t t2 = trace ? osir_cpu_now() : 0;
        uint64_t begin = pos;
        b.starts = starts + p->first;
        for (int j = 0; j < p->count; ++j) {
            uint64_t size = p->sizes[b.slot[j]];
            if (size > cap - pos) __builtin_trap();
            starts[p->first+j] = pos;
            pos += size;
        }
        int copies = batch < jobs ? (int)batch : (int)jobs;
        if (batch < 4 || pos - begin < 65536) copies = 1;
        atomic_store_explicit(&p->next, 0, memory_order_relaxed);
        osir_dispatch(copies, 1, copies, copies, osir_block_copy, &b);
        osir_rt_scratch_free(p->bytes);
        osir_rt_scratch_free(p->tables);
        if (trace) {
            uint64_t t3 = osir_cpu_now(), touched = 0;
            for (int k = 0; k < b.distinct; k += b.run) {
                int last = k + b.run < b.distinct ? k + b.run : b.distinct;
                touched += b.offsets[last-1] - b.offsets[k] + stride;
            }
            fprintf(stderr, "osir storage blocks=%d distinct=%d run=%d scratch=%llu touched=%llu output=%llu prepare_ns=%llu produce_ns=%llu convert_ns=%llu\n",
                    p->count,b.distinct,b.run,(unsigned long long)(workers*p->tab_stride+b.distinct*stride),
                    (unsigned long long)touched,(unsigned long long)(pos-begin),
                    (unsigned long long)(t1-t0),(unsigned long long)(t2-t1),(unsigned long long)(t3-t2));
        }
        p->first += batch;
    }
    return pos;
}

// Una tabla por tarea. Cada tarea recibe tramos en orden creciente:
// la guarda de distancia descarta posiciones de tramos anteriores y el
// máximo de las posiciones finales sigue siendo la última escritura.
typedef struct {
    osir_part_worker_t run;
    void *ctx;
    int64_t total, chunk, parts;
    atomic_int next;
} osir_table_jobs;

static void osir_table_job(int64_t lo, int64_t hi, int64_t task, void *raw) {
    (void)lo;
    (void)hi;
    osir_table_jobs *jobs = (osir_table_jobs *)raw;
    for (;;) {
        int p = atomic_fetch_add_explicit(&jobs->next, 1, memory_order_relaxed);
        if (p >= jobs->parts) return;
        int64_t start = p*jobs->chunk;
        int64_t end = start + jobs->chunk;
        jobs->run(start, end < jobs->total ? end : jobs->total, task, jobs->ctx);
    }
}

// Tablas de última posición: cero = ausente, i+1 = última escritura.
// La prueba del compilador permite cortar solo en múltiplos de block.
static int osir_table_run(int64_t total, int64_t threads, int64_t block,
                   osir_part_worker_t worker, void *ctx, uint32_t **slot,
                   uint64_t len, uint64_t *ends, int cached) {
    uint32_t *original = *slot;
    void *tables;
    int64_t blocks, limit, chunk, parts, rows;
    uint64_t available = osir_rt_env(2);
    if (threads > OSIR_MAX_PARTS) threads = OSIR_MAX_PARTS;
    if (available && available < (uint64_t)threads) threads = (int64_t)available;
    // Evitar truncar posiciones, replicar tablas grandes o cambiar el
    // significado de una tabla que el llamador ya había inicializado.
    if (threads <= 1 || total <= block || total > UINT32_MAX ||
        len == 0 || len > 65536 || total < 2*(int64_t)len) goto serial;
    for (uint64_t j = 0; j < len; ++j)
        if (original[j]) goto serial;

    blocks = 1 + (total-1)/block;
    // La versión con caché reparte tramos por un contador propio. Puede
    // ajustar el grano sin reservar una tabla para cada tramo.
    limit = threads * OSIR_PARTS_PER_THREAD;
    if (cached) limit *= 2;
    else if (limit > OSIR_MAX_PARTS) limit = OSIR_MAX_PARTS;
    chunk = (1 + (blocks-1)/limit)*block;
    parts = 1 + (total-1)/chunk;
    rows = cached && threads < parts ? threads : parts;
    tables = calloc(rows*len, cached ? sizeof(uint64_t) : sizeof(uint32_t));
    if (!tables) goto serial;
    *slot = (uint32_t *)tables;
    if (cached) {
        osir_table_jobs jobs;
        jobs.run = worker;
        jobs.ctx = ctx;
        jobs.total = total;
        jobs.chunk = chunk;
        jobs.parts = parts;
        atomic_init(&jobs.next, 0);
        osir_dispatch(rows, 1, rows, rows, osir_table_job, &jobs);
    } else {
        osir_dispatch(total, chunk, parts, threads, worker, ctx);
    }
    *slot = original;
    // Una posición posterior siempre es mayor. También se conserva el
    // cursor del último tramo que lo actualizó (cero indica que no lo hizo).
    for (int64_t i = 0; i < rows; ++i) {
        for (uint64_t j = 0; j < len; ++j) {
            uint64_t k = i*len + j;
            uint32_t pos = cached ? (uint32_t)((uint64_t *)tables)[k] : ((uint32_t *)tables)[k];
            if (pos > original[j]) original[j] = pos;
        }
        if (ends && ends[i]) ends[0] = ends[i];
    }
    free(tables);
    if (getenv("OSIR_TRACE_DEVICES"))
        fprintf(stderr, "osir table cpu block=%lld parts=%lld%s\n", (long long)block, (long long)parts, cached ? " cached" : "");
    return 1;
serial:
    if (cached) return 0; // El llamador conserva la versión con celdas u32.
    worker(0, total, 0, ctx);
    return 1;
}

void osir_rt_table(int64_t total, int64_t threads, int64_t block,
                   osir_part_worker_t worker, void *ctx, uint32_t **slot,
                   uint64_t len, uint64_t *ends) {
    osir_table_run(total, threads, block, worker, ctx, slot, len, ends, 0);
}

int osir_rt_table_cached(int64_t total, int64_t threads, int64_t block,
                         osir_part_worker_t worker, void *ctx, uint32_t **slot, uint64_t len) {
    return osir_table_run(total, threads, block, worker, ctx, slot, len, NULL, 1);
}

// Histogramas: cada tarea suma en su fila privada, que empieza a cero, y al
// final se suman las filas a la tabla del llamador celda a celda, módulo
// 2^bits. La suma modular es asociativa y conmutativa, así que da igual qué
// tramos recoge cada tarea; la tabla puede venir ya con cuentas. Las filas
// están separadas por múltiplos de 128 bytes, como espera el worker.
#define OSIR_HIST_MIN 32768
#define OSIR_HIST_MERGE(T) do { \
    T *dst = (T *)original; \
    for (int64_t r = 0; r < rows; ++r) { \
        const T *src = (const T *)((const char *)mem + r*stride); \
        for (uint64_t j = 0; j < len; ++j) dst[j] = (T)(dst[j] + src[j]); \
    } \
} while (0)

void osir_rt_histogram(int64_t total, int64_t threads, osir_part_worker_t worker,
                       void *ctx, void **slot, uint64_t len, int64_t bytes) {
    void *original = *slot, *mem = NULL;
    uint64_t available = osir_rt_env(2);
    int64_t rows, parts, chunk;
    size_t stride;
    if (threads > OSIR_MAX_PARTS) threads = OSIR_MAX_PARTS;
    if (available && available < (uint64_t)threads) threads = (int64_t)available;
    // Cada fila privada cuesta len sumas al combinar: al menos cuatro vueltas
    // por celda y fila, y una entrada que amortice el reparto.
    rows = threads;
    if (len && (uint64_t)rows > (uint64_t)total / (4*len)) rows = (int64_t)((uint64_t)total / (4*len));
    if (rows <= 1 || total < OSIR_HIST_MIN || len == 0 || len > 65536 ||
        (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8)) goto serial;
    stride = ((size_t)len*(size_t)bytes + 127) & ~(size_t)127;
    if (posix_memalign(&mem, 128, (size_t)rows*stride)) goto serial;
    memset(mem, 0, (size_t)rows*stride);
    parts = rows * OSIR_PARTS_PER_THREAD;
    chunk = 1 + (total-1)/parts;
    parts = 1 + (total-1)/chunk;
    *slot = mem;
    {
        osir_table_jobs jobs;
        jobs.run = worker;
        jobs.ctx = ctx;
        jobs.total = total;
        jobs.chunk = chunk;
        jobs.parts = parts;
        atomic_init(&jobs.next, 0);
        osir_dispatch(rows, 1, rows, rows, osir_table_job, &jobs);
    }
    *slot = original;
    switch (bytes) {
    case 1: OSIR_HIST_MERGE(uint8_t); break;
    case 2: OSIR_HIST_MERGE(uint16_t); break;
    case 4: OSIR_HIST_MERGE(uint32_t); break;
    default: OSIR_HIST_MERGE(uint64_t); break;
    }
    free(mem);
    if (getenv("OSIR_TRACE_DEVICES"))
        fprintf(stderr, "osir histogram cpu rows=%lld parts=%lld\n", (long long)rows, (long long)parts);
    return;
serial:
    worker(0, total, 0, ctx);
}
#undef OSIR_HIST_MERGE

// Cada partición transforma su entrada x en a*x+b módulo 2^bits.
// Evaluamos el mismo kernel con 0 y, solo si hace falta, con 1.
// Una cadena de select conserva x o devuelve una constante. Si f(0)
// es distinto de cero ya sabemos que se trata de una constante.
enum { OSIR_CONSTANT, OSIR_TRANSLATION, OSIR_RESET, OSIR_AFFINE };
typedef struct {
    osir_part_worker_t run;
    void *ctx;
    unsigned char *seeds, *parts;
    int bytes, kind;
    uint64_t a[OSIR_MAX_PARTS], b[OSIR_MAX_PARTS];
    int redo[OSIR_MAX_PARTS];
} osir_scan_ctx;

static uint64_t osir_scan_read(unsigned char *p, int bytes) {
    switch (bytes) {
        case 1: return *p;
        case 2: { uint16_t x; memcpy(&x, p, 2); return x; }
        case 4: { uint32_t x; memcpy(&x, p, 4); return x; }
        default: { uint64_t x; memcpy(&x, p, 8); return x; }
    }
}

static void osir_scan_write(unsigned char *p, int bytes, uint64_t x) {
    switch (bytes) {
        case 1: *p = (uint8_t)x; break;
        case 2: { uint16_t v = (uint16_t)x; memcpy(p, &v, 2); break; }
        case 4: { uint32_t v = (uint32_t)x; memcpy(p, &v, 4); break; }
        default: memcpy(p, &x, 8); break;
    }
}

// Suma modular por bloque sin escribir prefijos provisionales. memcpy
// permite las mismas entradas desalineadas que el código generado.
typedef struct {
    const unsigned char *src;
    int bytes;
    uint64_t sums[OSIR_MAX_PARTS];
} osir_sum_ctx;

static void osir_sum_block(int64_t lo, int64_t hi, int64_t i, void *arg) {
    osir_sum_ctx *s = (osir_sum_ctx *)arg;
#define OSIR_SUM(T) do { \
    T sum = 0; \
    for (int64_t j = lo; j < hi; ++j) { \
        T x; memcpy(&x, s->src + j*sizeof(T), sizeof(T)); \
        sum += x; \
    } \
    s->sums[i] = sum; \
} while (0)
    switch (s->bytes) {
        case 1: OSIR_SUM(uint8_t); break;
        case 2: OSIR_SUM(uint16_t); break;
        case 4: OSIR_SUM(uint32_t); break;
        default: OSIR_SUM(uint64_t); break;
    }
#undef OSIR_SUM
}

void osir_rt_scan_sum(int64_t total, int64_t threads, int64_t grain,
                      osir_part_worker_t worker, void *ctx, void *seeds, void *parts,
                      int32_t bytes, const void *input) {
    if (total <= 0) { memcpy(parts, seeds, bytes); return; }
    if (threads <= 1 || total/2 < grain || osir_rt_env(2) == 1) {
        worker(0, total, 0, ctx);
        return;
    }
    osir_sum_ctx s;
    s.src = (const unsigned char *)input;
    s.bytes = bytes;
    int64_t n = osir_rt_auto_parts(total, threads, grain, osir_sum_block, &s);
    unsigned char *p = (unsigned char *)seeds;
    uint64_t x = osir_scan_read(p, bytes);
    for (int64_t i = 0; i < n; ++i) {
        osir_scan_write(p + i*bytes, bytes, x);
        x += s.sums[i];
    }
    // El pool conserva las fronteras aunque cambie el número de trabajadores.
    osir_rt_auto_parts(total, threads, grain, worker, ctx);
    osir_scan_write((unsigned char *)parts, bytes, x);
    if (getenv("OSIR_TRACE_DEVICES"))
        fprintf(stderr, "osir scan cpu kind=sum n=%lld parts=%lld replay=0\n",
                (long long)total, (long long)n);
}

static void osir_scan_prepare(int64_t lo, int64_t hi, int64_t i, void *arg) {
    osir_scan_ctx *s = (osir_scan_ctx *)arg;
    unsigned char *seed = s->seeds + i*s->bytes, *result = s->parts + i*s->bytes;
    // La primera partición conoce el estado inicial real.
    if (i) osir_scan_write(seed, s->bytes, 0);
    s->run(lo, hi, i, s->ctx);
    s->b[i] = osir_scan_read(result, s->bytes);
    s->a[i] = 0;
    if (!i) return;
    if (s->kind == OSIR_TRANSLATION) {
        s->a[i] = 1;
    } else if (s->kind == OSIR_AFFINE || (s->kind == OSIR_RESET && !s->b[i])) {
        osir_scan_write(seed, s->bytes, 1);
        s->run(lo, hi, i, s->ctx);
        s->a[i] = osir_scan_read(result, s->bytes) - s->b[i];
    }
}

static void osir_scan_replay(int64_t lo, int64_t hi, int64_t i, void *arg) {
    osir_scan_ctx *s = (osir_scan_ctx *)arg;
    if (!s->redo[i]) return;
    if (s->kind != OSIR_RESET) {
        s->run(lo, hi, i, s->ctx);
        return;
    }
    // Al primer cambio de estado, ambas ejecuciones ya han pasado por
    // un reinicio y el resto de la salida es idéntico. Si se reinicia al
    // mismo valor, repetir de más es seguro. Crecer por tramos amortiza
    // las llamadas cuando los reinicios están muy separados.
    uint64_t x = osir_scan_read(s->seeds + i*s->bytes, s->bytes);
    for (int64_t span = 32; lo < hi; ) {
        int64_t end = hi-lo > span ? lo+span : hi;
        s->run(lo, end, i, s->ctx);
        if (osir_scan_read(s->parts + i*s->bytes, s->bytes) != x) break;
        lo = end;
        if (span < 65536) span *= 4;
    }
}

void osir_rt_scan(int64_t total, int64_t threads, int64_t grain,
                  osir_part_worker_t worker, void *ctx, void *seeds, void *parts,
                  int32_t bytes, int32_t kind, int32_t replay) {
    if (total <= 0) { memcpy(parts, seeds, bytes); return; }
    if (threads <= 1 || total/2 < grain || osir_rt_env(2) == 1) {
        worker(0, total, 0, ctx);
        return;
    }
    osir_scan_ctx s;
    s.run = worker;
    s.ctx = ctx;
    s.seeds = (unsigned char *)seeds;
    s.parts = (unsigned char *)parts;
    s.bytes = bytes;
    s.kind = kind;
    int64_t n = osir_rt_auto_parts(total, threads, grain, osir_scan_prepare, &s);
    uint64_t mask = UINT64_MAX >> (64 - 8*bytes);
    uint64_t x = s.b[0];
    int corrections = 0;
    s.redo[0] = 0;
    for (int64_t i = 1; i < n; ++i) {
        unsigned char *seed = s.seeds + i*bytes;
        s.redo[i] = replay && x != osir_scan_read(seed, bytes);
        if (s.redo[i]) {
            ++corrections;
            osir_scan_write(seed, bytes, x);
        }
        x = (s.a[i]*x + s.b[i]) & mask;
    }
    if (corrections) osir_rt_auto_parts(total, threads, grain, osir_scan_replay, &s);
    osir_scan_write(s.parts, bytes, x);
    if (getenv("OSIR_TRACE_DEVICES"))
        fprintf(stderr, "osir scan cpu kind=%d n=%lld parts=%lld replay=%d\n",
                kind, (long long)total, (long long)n, corrections);
}

// Rama elegida en el sitio `s` (−1: aún ninguna; −2: no hay ese sitio).
int64_t osir_rt_variante_elegida(int32_t* const* elegidas, int64_t n, int64_t s) {
    if (s < 0 || s >= n) {
        return -2;
    }
    return __atomic_load_n(elegidas[s], __ATOMIC_RELAXED);
}

// Fuerza la rama `k` del sitio `s` (−1 quita el forzado): 0, o −1 si no hay ese sitio o
// esa rama. Forzar también la deja como elegida: un `once` la usa desde la siguiente
// llamada y la conserva al quitar el forzado.
int64_t osir_rt_variante_forzar(int32_t* const* forzadas, int32_t* const* elegidas, const int32_t* ramas, int64_t n,
                                int64_t s, int64_t k) {
    if (s < 0 || s >= n || k < -1 || k >= ramas[s]) {
        return -1;
    }
    __atomic_store_n(forzadas[s], (int32_t)k, __ATOMIC_RELAXED);
    if (k >= 0) {
        __atomic_store_n(elegidas[s], (int32_t)k, __ATOMIC_RELAXED);
    }
    return 0;
}

#ifdef __cplusplus
}
#endif
