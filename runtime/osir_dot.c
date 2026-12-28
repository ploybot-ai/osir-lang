// Bibliotecas --target=auto. Cada dispositivo recibe filas completas y disjuntas.
// Un proveedor síncrono devuelve cero solo si escribió todas sus filas.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*worker_fn)(int64_t, int64_t, void *);
typedef struct { worker_fn fn; void *ctx; } cpu_job;
extern uint64_t osir_rt_env(int32_t);
extern int64_t osir_rt_chunk(int64_t, int64_t, int64_t);
extern int64_t osir_rt_auto_parts(int64_t, int64_t, int64_t,
                                      void (*)(int64_t, int64_t, int64_t, void *), void *);

static void run_rows(int64_t first, int64_t end, int64_t part, void *ptr) {
    (void)part;
    cpu_job *j = ptr;
    j->fn(first, end, j->ctx);
}

// El coste depende de filas × dimensión. El pool limita a 64 particiones.
void osir_rt_dot_cpu(int64_t rows, int64_t dim, int64_t limit, worker_fn fn, void *ctx) {
    uint64_t available = osir_rt_env(2);
    if (available && available < (uint64_t)limit) limit = (int64_t)available;
    cpu_job job = {fn, ctx};
    osir_rt_auto_parts(rows, limit, 16384 / dim, run_rows, &job);
}

typedef void (*cpu_fn)(const float *, const float *, float *, uint64_t, uint64_t);
typedef int (*dot_fn)(const float *, const float *, float *, uint64_t, uint64_t);
#ifdef __APPLE__
static int metal_dot(const float *, const float *, float *, uint64_t, uint64_t);
static int neural_dot(const float *, const float *, float *, uint64_t, uint64_t);
static dot_fn providers[2] = {metal_dot, NULL};
static int allow_neural;
static pthread_once_t init = PTHREAD_ONCE_INIT;

static void init_devices(void) {
    const char *allow = getenv("OSIR_NPU_FP16");
    allow_neural = allow && allow[0] == '1' && !allow[1];
    if (allow_neural) providers[1] = neural_dot;
}
#else
static dot_fn providers[2];
#endif

// El bloqueo cubre también la vida de los callbacks. Llamadas simultáneas o
// recursivas siguen por LLVM sin esperar por el acelerador.
static pthread_mutex_t devices = PTHREAD_MUTEX_INITIALIZER;
typedef struct {
    const void *kernel;
    uint64_t dim, calls, size_class;
    int warm[2];
    unsigned cpu_samples;
    // Coste de pared por elemento, indexado por máscara (0 CPU, 1 +GPU,
    // 2 +NPU, 3 ambas). Un acelerador lento no penaliza al otro.
    double cost[4];
    double rate[3]; // filas/ns, incluido el traslado
} profile;
enum { PROFILES = 256 };
static profile profiles[PROFILES];

int osir_rt_set_dot_device(int device, dot_fn fn) {
    if (device < 1 || device > 2 || pthread_mutex_trylock(&devices)) return -1;
#ifdef __APPLE__
    pthread_once(&init, init_devices);
#endif
    providers[device - 1] = fn;
    for (int i = 0; i < PROFILES; ++i) {
        profiles[i] = (profile){0};
    }
    pthread_mutex_unlock(&devices);
    return 0;
}

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

// Con `osirc build-exe|build-lib --observe`, lo que se copia a la GPU y lo que tarda, por función: lo suma y lo escribe
// optimizar/observa.c. Sin esa opción no se define OSIR_OBS, y nada de lo que va en OBS(...) se compila.
static int fuente_nombre(const char *, const char **);
#ifdef OSIR_OBS
#define OBS(...) __VA_ARGS__
// En el orden de GPU_QUE, en observa.c. Un kernel, una espera del host y una compilación para la GPU; lo que sube: una zona
// residente entera, lo que el host anuncia que ha cambiado en ella, un argumento que no es residente (en cada llamada) y
// escalares y demás; lo que baja: la salida de un bucle, lo que el host pide, lo que vuelve porque lo va a tocar la CPU y las trampas;
// y las copias de la GPU a la GPU.
enum { OBS_CALCULA, OBS_ESPERA, OBS_COMPILA, OBS_ZONA, OBS_CAMBIO, OBS_SUELTO, OBS_PASO, OBS_SALIDA, OBS_PIDE, OBS_CPU, OBS_TRAMPA, OBS_DENTRO };
extern int osir_obs_gpu_mira(void);
extern void osir_obs_gpu(const char *nombre, int n, int que, uint64_t veces, uint64_t bytes, uint64_t ns);
// `fuente`: el código del kernel, que lleva dentro el nombre de su función, o NULL si no es de ninguna.
static void obs_anota(const char *fuente, int que, uint64_t veces, uint64_t bytes, uint64_t ns) {
    if (!osir_obs_gpu_mira()) return;
    const char *nombre;
    const int n = fuente_nombre(fuente, &nombre);
    osir_obs_gpu(nombre, n, que, veces, bytes, ns);
}
// Un bucle que dentro de un lote acaba en la CPU: de qué función es y por qué. Sin código de GPU no lleva su nombre: es la función en marcha.
extern int osir_obs_funcion(char *, int);
static const char *obs_porque; // lo que ha fallado al encolarlo
static int obs_dicho;          // de este bucle ya se ha dicho: sus trozos en la CPU son él mismo
static void obs_sale(int *nada) { (void)nada, obs_dicho = 0; }
static void obs_a_la_cpu(const char *fuente, const char *motivo) {
    if (!getenv("OSIR_TRACE_LOTE")) return;
    char en[64] = "";
    const char *nombre;
    int n = fuente_nombre(fuente, &nombre);
    if (!n) n = osir_obs_funcion(en, sizeof en), nombre = en;
    fprintf(stderr, "osir lote: a la CPU %.*s: %s\n", n, nombre, motivo);
}
#else
#define OBS(...)
#endif

// Misma disposición que el descriptor de generic/devices.rs.
enum { FULL, INPUT, OUTPUT, COUNT, VALUE, TRAP, PARTIAL, GPU_COUNT };
// Las cuentas de `--count` dentro de un kernel. Solo en los programas que cuentan: sin OSIR_CONTAR no se compila nada de esto.
#ifdef OSIR_CONTAR
#define CUENTA(...) __VA_ARGS__
#define ES_CUENTA(a) ((a).kind == GPU_COUNT)
#else
#define CUENTA(...)
#define ES_CUENTA(a) 0
#endif
typedef struct { void *ptr; uint64_t len; uint32_t kind, size; } buffer;
typedef void (*part_fn)(int64_t, int64_t, int64_t, void *);
typedef void (*merge_fn)(const void *, uint64_t, void *);
typedef struct {
    const char *source;
    buffer *args;
    uint64_t count;
    const unsigned char *model;
    uint64_t bytes;
    merge_fn merge;
    void *parts;
    size_t stride;
    uint64_t chunk, rows, prefix; // par_compact: fronteras de la primera pasada
    part_fn worker;
    void *ctx;
    int64_t threads, grain;
    // Producto escalar con ABI compacta.
    cpu_fn cpu;
    int relu;
    const float *q, *db;
    float *out;
    uint64_t dim;
} task;

OBS(
// Por qué no puede ir en un lote, o lo que ha dejado dicho quien no ha podido encolarlo.
static const char *obs_motivo(const task *t, int64_t rows) {
    if (!t->source) return "el bucle no tiene código de GPU";
    if (t->parts || t->merge) return "junta resultados parciales, de una reducción o una selección: en un lote no va a la GPU";
    if (t->bytes == 3) return "es un producto escalar suelto: en un lote no va a la GPU";
    if (rows > UINT32_MAX - 255) return "tiene demasiadas filas";
    for (uint64_t i = 0; i < t->count; ++i)
        if (t->args[i].kind <= OUTPUT && (t->args[i].len > SIZE_MAX / t->args[i].size || (t->args[i].kind != FULL && t->args[i].len < (uint64_t)rows)))
            return "un argumento tiene menos elementos que filas el bucle";
    return obs_porque ? obs_porque : "la GPU no lo ha aceptado";
})

typedef struct {
    task *t;
    uint64_t start, rows, elapsed, partial;
    int device, status;
    int cold; // subió un buffer residente por primera vez: su tiempo no mide el dispositivo
    pthread_t thread;
    uint64_t seq;
    int trace, copy;
    uint64_t shared, resident, upload, download;
    uint64_t prepare_ns, launch_ns, barrier_ns, gpu_ns;
} job;

#ifdef __APPLE__
static int metal_loop(job *);
static int neural_loop(job *);
static int metal_encode(task *, uint64_t);
static int metal_flush(void);
static void metal_corta(void);
static int metal_acabado(void);
static void metal_drop_resident(void *);
static int metal_unified(void);
static int metal_nax_disponible(void);
static unsigned metal_nax_caps_public(void);
static int metal_gpu(char *, uint64_t, uint64_t *, uint64_t *);
static uint32_t lote_trap_bits;
static double lote_gpu_s, lote_enc_s;
enum { MAX_MUESTRAS_METAL = 2048 };
static int lote_trace, lote_muestras;
#elif defined(__linux__)
// GPU NVIDIA (osir_cuda.c, concatenado detrás).
static int cuda_loop(job *);
static int cuda_ready(const char *);
static int cuda_gpu(char *, uint64_t, uint64_t *, uint64_t *);
static unsigned metal_nax_caps_public(void) { return 0u; }
#else
static unsigned metal_nax_caps_public(void) { return 0u; }
#endif

// Memoria residente: zonas que el llamador promete no cambiar (los pesos de un modelo,
// la caché KV) salvo los tramos que anuncie con osir_rt_residente_cambia. Un
// acelerador con memoria propia copia la zona la primera vez que un bucle la lee y
// después solo los tramos cambiados; en el Mac (memoria unificada) solo se registra.
// Fuera del modo lote de CUDA (osir_cuda.c), la salida de un bucle vuelve siempre al
// host. Todas toman `devices`, así que nunca coinciden con un lanzamiento.
typedef struct {
    const char *ptr;
    uint64_t bytes, lo, hi; // [lo, hi): bytes cambiados desde la última copia
    uint64_t device;        // copia en el acelerador; 0 si aún no la hay
    uint64_t dlo, dhi;      // [dlo, dhi): lo que el modo lote de CUDA escribió en la copia y el host no tiene
    uint64_t failed;        // cuándo no tuvo memoria el acelerador, o 0: se copia en cada llamada
    int fijada;             // en el host: 0, no ha vuelto nada grande; 1, una vez; 2, fijada; 3, no se puede (cuda_fija)
    OBS(const char *escribe;) // el último kernel de un lote que ha escrito en ella
#ifdef __linux__
    struct cuda_libro *libro; // la zona va por páginas (osir_rt_residente_paginas)
#endif
#ifdef __APPLE__
    void *metal_buf;
    uintptr_t metal_lo;
#endif
} resident;
// Ordenadas por `ptr` (no se solapan): un modelo registra más de mil, y cada argumento de
// cada lanzamiento busca la suya.
static resident *residents;
static size_t resident_count, resident_cap;
static uint64_t resident_bytes, resident_limit = UINT64_MAX;

int osir_rt_residente_limite(uint64_t bytes) {
    pthread_mutex_lock(&devices);
    int ok = resident_bytes <= bytes;
    if (ok) resident_limit = bytes;
    pthread_mutex_unlock(&devices);
    return ok ? 0 : -1;
}

uint64_t osir_rt_residente_bytes(void) {
    pthread_mutex_lock(&devices);
    uint64_t bytes = resident_bytes;
    pthread_mutex_unlock(&devices);
    return bytes;
}
#ifdef __linux__
static void cuda_drop(resident *);
static void cuda_announce(resident *, uint64_t, uint64_t);
static void cuda_fetch(const char *, uint64_t);
static int cuda_flush(void);
#ifdef OSIR_IO_TANDA
static int cuda_send(void);
#endif
static int cuda_batch_begin(void);
static void cuda_ask_block(uint32_t);
static int cuda_upload(const char *, int);
static uint64_t cuda_paginas(uint64_t, uint64_t *, uint64_t *);
static uint64_t cuda_vuelta(const resident *);
static int cuda_libro_abre(resident *, uint64_t);
static int cuda_ocupa(resident *, uint64_t, uint64_t);
static int64_t cuda_comparte(resident *, resident *, uint64_t);
static int cuda_enqueue_nucleo(const char *, uint32_t, uint32_t, const uint64_t *, const uint64_t *, uint32_t, uint32_t);
static int cuda_batch_end(void);
static int cuda_batch_loose(void);
static int cuda_batch_loop(task *, int64_t, int64_t, int64_t *);
static void cuda_cpu_after_batch(void);
static _Thread_local int cuda_traidos; // este hilo ya ha traído lo que lee su bucle
#endif

// Número de zonas que empiezan en `p` o antes.
static size_t resident_upto(const char *p) {
    size_t lo = 0, hi = resident_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if ((uintptr_t)residents[mid].ptr <= (uintptr_t)p) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// 0 si registra la zona; -1 si es vacía o solapa con otra registrada.
int osir_rt_residente(const void *ptr, uint64_t bytes) {
    const char *p = ptr;
    int status = -1;
    uintptr_t begin = (uintptr_t)p;
    if (!p || !bytes || bytes > UINTPTR_MAX - begin) return -1;
    pthread_mutex_lock(&devices);
    if (bytes > resident_limit - resident_bytes) goto out;
    size_t at = resident_upto(p);
    if (at > 0 && begin < (uintptr_t)residents[at - 1].ptr + residents[at - 1].bytes) goto out;
    if (at < resident_count && (uintptr_t)residents[at].ptr < begin + bytes) goto out;
    if (resident_count == resident_cap) {
        size_t cap = resident_cap ? 2 * resident_cap : 64;
        resident *grown = realloc(residents, cap * sizeof *grown);
        if (!grown) goto out;
        residents = grown;
        resident_cap = cap;
    }
    memmove(&residents[at + 1], &residents[at], (resident_count - at) * sizeof *residents);
    residents[at] = (resident){.ptr = p, .bytes = bytes};
    ++resident_count;
    resident_bytes += bytes;
    status = 0;
out:
    pthread_mutex_unlock(&devices);
    return status;
}

static int resident_upload(const char *p, int ceros) {
    pthread_mutex_lock(&devices);
    const size_t at = resident_upto(p);
    int status = at && p < residents[at - 1].ptr + residents[at - 1].bytes ? 0 : -1;
#ifdef __linux__
    if (!status) status = cuda_upload(p, ceros);
#else
    (void)ceros;
#endif
    pthread_mutex_unlock(&devices);
    return status;
}

// Copia ya al acelerador la zona que contiene `ptr`, sin esperar a que un bucle la use. -1 si no está
// registrada o si no cabe: entonces seguiría valiendo, pero se copiaría en cada llamada. En el Mac no
// hay nada que copiar.
int osir_rt_residente_sube(const void *ptr) {
    return resident_upload(ptr, 0);
}

// Lo mismo con una zona recién creada, que el llamador asegura que está entera a cero: el acelerador la
// pone a cero él mismo, y no se lee ni se copia la memoria del host.
int osir_rt_residente_ceros(const void *ptr) {
    return resident_upload(ptr, 1);
}

// Lo mismo con todas las que hay registradas. Para llamarla con los pesos ya registrados y antes de repartir el resto de la memoria: si
// una espera a que un bucle la use, puede que entonces ya no quepa. Da los bytes de las que no han cabido.
uint64_t osir_rt_residentes_suben(void) {
    uint64_t faltan = 0;
    pthread_mutex_lock(&devices);
#ifdef __linux__
    for (size_t i = 0; i < resident_count; ++i)
        if (!residents[i].libro && cuda_upload(residents[i].ptr, 0)) faltan += residents[i].bytes;
#endif
    pthread_mutex_unlock(&devices);
    return faltan;
}

// El host escribió [lo, hi) de la zona.
static void resident_wrote(resident *r, uint64_t lo, uint64_t hi) {
#ifdef __linux__
    const uint64_t vuelta = cuda_vuelta(r);
    if (vuelta) {
        const uint64_t antes = lo / vuelta * vuelta;
        if (hi - antes > vuelta) lo = 0, hi = vuelta; // Cruza el final del anillo: el host lo tiene entero al día (cuda_announce).
        else lo -= antes, hi -= antes;
    }
#endif
    if (r->lo == r->hi) {
        r->lo = lo;
        r->hi = hi;
    } else {
        if (lo < r->lo) r->lo = lo;
        if (hi > r->hi) r->hi = hi;
    }
}

// El host escribió [ptr, ptr+bytes): la próxima lectura en el acelerador lo recopia.
void osir_rt_residente_cambia(const void *ptr, uint64_t bytes) {
    uintptr_t p = (uintptr_t)ptr;
    if (!p || !bytes || bytes > UINTPTR_MAX - p) return;
    pthread_mutex_lock(&devices);
    // El tramo puede empezar en un hueco y cruzar varias zonas.
    size_t at = resident_upto(ptr);
    for (size_t i = at ? at - 1 : 0; i < resident_count; ++i) {
        resident *r = &residents[i];
        uintptr_t start = (uintptr_t)r->ptr;
        if (start >= p + bytes) break;
        if (p >= start + r->bytes) continue;
        uint64_t lo = p > start ? p - start : 0;
        uint64_t hi = p + bytes < start + r->bytes ? p + bytes - start : r->bytes;
#ifdef __linux__
        cuda_announce(r, lo, hi);
#endif
        resident_wrote(r, lo, hi);
    }
    pthread_mutex_unlock(&devices);
}

// Nadie va a leer lo que tiene la zona que empieza en `ptr`: lo que la GPU haya escrito en ella no vuelve al host, ni
// llega a la GPU lo que el host haya escrito. Sigue registrada.
void osir_rt_residente_olvida(const void *ptr) {
    pthread_mutex_lock(&devices);
    const size_t at = resident_upto(ptr);
    if (at && residents[at - 1].ptr == ptr) {
        resident *r = &residents[at - 1];
        r->lo = r->hi = r->dlo = r->dhi = 0;
    }
    pthread_mutex_unlock(&devices);
}

#ifdef __APPLE__
static int lote_suelto;
static int lote_suelto_fallo;
static void lote_vaciar(void);
#else
enum { lote_suelto = 0 };
#endif

// Antes de liberar la zona o de cambiarla sin avisar. `ptr` es el que se registró.
void osir_rt_residente_suelta(const void *ptr) {
    if (!ptr) return;
#ifdef __APPLE__
    if (lote_suelto) lote_vaciar();
#endif
    pthread_mutex_lock(&devices);
    size_t at = resident_upto(ptr);
    if (at && residents[at - 1].ptr == ptr) {
        size_t i = at - 1;
#ifdef __linux__
        if (residents[i].device) cuda_drop(&residents[i]);
#elif defined(__APPLE__)
        if (residents[i].metal_buf) metal_drop_resident(residents[i].metal_buf);
#endif
        resident_bytes -= residents[i].bytes;
        memmove(&residents[i], &residents[i + 1], (resident_count - i - 1) * sizeof *residents);
        --resident_count;
    }
    pthread_mutex_unlock(&devices);
}

// El host va a leer [ptr, ptr+bytes) de una zona residente: trae lo que el modo lote de CUDA
// escribió ahí en la GPU. En el Mac (memoria unificada), espera si queda un lote suelto.
void osir_rt_residente_trae(const void *ptr, uint64_t bytes) {
#ifdef __linux__
    pthread_mutex_lock(&devices);
    cuda_fetch(ptr, bytes);
    pthread_mutex_unlock(&devices);
#elif defined(__APPLE__)
    (void)ptr;
    (void)bytes;
    if (lote_suelto) lote_vaciar();
#else
    (void)ptr;
    (void)bytes;
#endif
}

// --- zonas por páginas ---
//
// Una zona de siempre tiene en el acelerador su memoria entera desde el primer uso. La de
// osir_rt_residente_paginas tiene ahí las direcciones, y la memoria se pide por páginas (osir_rt_residente_ocupa) al ir
// a escribir en ella. Dos zonas pueden ver las mismas páginas (osir_rt_residente_comparte): la que
// vaya a escribir en una compartida pide antes la suya. Solo con CUDA y memoria virtual.

// Reserva páginas hasta tener `bytes` entre las usadas y las libres, o las que quepan. Deja en `grano` lo que
// mide cada una y en `libres` cuántas no usa nadie, y da cuántas hay. 0 si aquí no se puede.
uint64_t osir_rt_paginas(uint64_t bytes, uint64_t *grano, uint64_t *libres) {
    uint64_t n = 0;
    *grano = *libres = 0;
#ifdef __linux__
    pthread_mutex_lock(&devices);
    n = cuda_paginas(bytes, grano, libres);
    pthread_mutex_unlock(&devices);
#else
    (void)bytes;
#endif
    return n;
}

// Como osir_rt_residente, por páginas y sin ninguna todavía. `ptr`, múltiplo de 256. Con `anillo`, que es un múltiplo del
// grano, el byte i y el i + anillo son el mismo en el acelerador, y `bytes` no puede pasar del doble. En la memoria del host
// también tienen que serlo. -1 si solapa o si no se puede.
int osir_rt_residente_paginas(const void *ptr, uint64_t bytes, uint64_t anillo) {
#ifdef __linux__
    if (((uintptr_t)ptr & 255) || osir_rt_residente(ptr, bytes)) return -1;
    pthread_mutex_lock(&devices);
    const int status = cuda_libro_abre(&residents[resident_upto(ptr) - 1], anillo);
    pthread_mutex_unlock(&devices);
    if (status) osir_rt_residente_suelta(ptr);
    return status;
#else
    (void)ptr, (void)bytes, (void)anillo;
    return -1;
#endif
}

#ifdef __linux__
// La zona por páginas que contiene [p, p+bytes), o NULL. Con `devices` tomado.
static resident *resident_paged(const char *p, uint64_t bytes) {
    const size_t at = resident_upto(p);
    resident *r = at ? &residents[at - 1] : NULL;
    return r && r->libro && bytes <= r->bytes && (uint64_t)(p - r->ptr) <= r->bytes - bytes ? r : NULL;
}
#endif

// Antes de escribir [ptr, ptr+bytes): que sus páginas estén y no las vea otra zona. Las que faltan
// salen de las reservadas y traen lo que tuvieran. -1 si no quedan o si no es una zona por páginas.
int osir_rt_residente_ocupa(const void *ptr, uint64_t bytes) {
    int status = -1;
#ifdef __linux__
    pthread_mutex_lock(&devices);
    resident *r = resident_paged(ptr, bytes);
    if (r) status = cuda_ocupa(r, (uint64_t)((const char *)ptr - r->ptr), bytes);
    pthread_mutex_unlock(&devices);
#else
    (void)ptr, (void)bytes;
#endif
    return status;
}

// La zona que empieza en `a` pasa a ver las páginas de la que empieza en `de` que caen enteras en sus `bytes`
// primeros bytes, en lugar de las suyas. Da cuántos bytes comparten, desde el principio: el resto hay
// que copiarlo. -1 si alguna no va por páginas o es un anillo.
int64_t osir_rt_residente_comparte(const void *a, const void *de, uint64_t bytes) {
    int64_t n = -1;
#ifdef __linux__
    pthread_mutex_lock(&devices);
    resident *x = resident_paged(a, 0), *y = resident_paged(de, bytes);
    if (x && y && x != y && x->ptr == a && y->ptr == de && bytes <= x->bytes) n = cuda_comparte(x, y, bytes);
    pthread_mutex_unlock(&devices);
#else
    (void)a, (void)de, (void)bytes;
#endif
    return n;
}

static void *launch(void *ptr) {
    job *j = ptr;
    task *t = j->t;
    if (t->cpu) {
        j->status = providers[j->device](t->q, t->db+j->start*t->dim, t->out+j->start, j->rows, t->dim);
        if (!j->status && t->relu) {
            for (uint64_t i=j->start; i<j->start+j->rows; ++i)
                if (t->out[i]<0) t->out[i]=0;
        }
    } else {
#ifdef __APPLE__
        j->status = j->device == 0 ? metal_loop(j) : neural_loop(j);
#elif defined(__linux__)
        j->status = j->device == 0 ? cuda_loop(j) : -1;
#else
        j->status = -1;
#endif
    }
    j->elapsed = now_ns() - j->elapsed;
    return NULL;
}

#if defined(__linux__) || defined(__APPLE__)
// Un hilo fijo por dispositivo en vez de uno nuevo por llamada: en Linux, crear el hilo y fijar
// en él el contexto de CUDA (cuCtxSetCurrent en un hilo nuevo) cuesta 0,3–0,5 ms en una L4, más
// que muchos kernels de un token; en macOS evita el coste de pthread_create/pthread_join en cada
// despacho fuera de lote. Un hueco por dispositivo: quien lanza espera si está ocupado, y cada
// trabajo espera a su número.
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    job *pending;
    uint64_t posted, finished;
    int started;
} device_queue;
static device_queue device_queues[2] = {
    {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER, NULL, 0, 0, 0},
    {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER, NULL, 0, 0, 0},
};

static void *device_main(void *arg) {
    device_queue *q = arg;
    pthread_mutex_lock(&q->mu);
    for (;;) {
        while (!q->pending) pthread_cond_wait(&q->go, &q->mu);
        job *j = q->pending;
        pthread_mutex_unlock(&q->mu);
        launch(j);
        pthread_mutex_lock(&q->mu);
        q->pending = NULL;
        ++q->finished;
        pthread_cond_broadcast(&q->done);
    }
    return NULL;
}

static int device_submit(int d, job *j) {
    device_queue *q = &device_queues[d];
    pthread_mutex_lock(&q->mu);
    if (!q->started) {
        pthread_t th;
        if (pthread_create(&th, NULL, device_main, q)) {
            pthread_mutex_unlock(&q->mu);
            return -1;
        }
        pthread_detach(th);
        q->started = 1;
    }
    while (q->pending) pthread_cond_wait(&q->done, &q->mu);
    q->pending = j;
    j->seq = ++q->posted;
    pthread_cond_signal(&q->go);
    pthread_mutex_unlock(&q->mu);
    return 0;
}

static void device_wait(int d, job *j) {
    device_queue *q = &device_queues[d];
    pthread_mutex_lock(&q->mu);
    while (q->finished < j->seq) pthread_cond_wait(&q->done, &q->mu);
    pthread_mutex_unlock(&q->mu);
}
#endif

static double update(double old, uint64_t rows, uint64_t ns) {
    double rate = (double)rows / (ns + 1);
    return old > 0 ? 0.75 * old + 0.25 * rate : rate;
}

static void compact_prefix(int64_t first, int64_t end, int64_t part, void *ctx) {
    task *t = ctx;
    if ((uint64_t)first < t->prefix) t->worker(first, end, part, t->ctx);
}

static int64_t cpu_prefix(task *t, uint64_t rows) {
    if (t->chunk) {
        t->prefix = rows;
        osir_rt_auto_parts(t->rows, t->threads, t->grain, compact_prefix, t);
        return 0; // escritura: el total ya se calculó al contar
    }
    if (t->cpu) {
        t->cpu(t->q, t->db, t->out, rows, t->dim);
        return 0;
    }
    return osir_rt_auto_parts(rows, t->threads, t->grain, t->worker, t->ctx);
}

// Diagnostic calls only. The caller also runs work in the CPU pool.
// Time its wait from its last completed partition to the return of the
// synchronous dispatch. Only the caller writes caller_done.
typedef struct {
    task *t;
    pthread_t caller;
    uint64_t entered, caller_done;
} cpu_trace;

static void measured_part(int64_t lo, int64_t hi, int64_t part, void *ctx) {
    cpu_trace *c = ctx;
    uint64_t empty = 0;
    __atomic_compare_exchange_n(&c->entered, &empty, now_ns(), 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    c->t->worker(lo, hi, part, c->t->ctx);
    if (pthread_equal(pthread_self(), c->caller)) c->caller_done = now_ns();
}

// Fixed split for independent maps. Keep measurements separate from the
// adaptive profiles: a forced slow transfer must not train the next call.
static _Thread_local int policy_share = -1;
static _Thread_local int sampled, missed;

int osir_rt_device_sample(void) {
    int ok = sampled && !missed;
    sampled = missed = 0;
    return ok;
}

// Mientras esté puesto, los bucles de este hilo no prueban la GPU. El reparto automático se ajusta
// midiendo, y con él cambia el orden de las sumas `reassoc`: dos llamadas iguales pueden dar bits
// distintos. No toca lo que se encola en un lote. Devuelve lo que había.
static _Thread_local int solo_cpu;

int osir_rt_solo_cpu(int si) {
    int antes = solo_cpu;
    solo_cpu = si != 0;
    return antes;
}

// Lo que cada bucle mira del entorno. `getenv` recorre todas las variables y en macOS va detrás de un
// cerrojo de todo el proceso: con bucles pequeños abiertos desde varios hilos, los hilos se esperaban
// unos a otros. El compilador rodea con `osir_rt_entorno` las funciones que abren varios bucles, y
// entre las dos llamadas cada variable se lee una vez por hilo. Fuera se lee cada vez, así que se
// puede cambiar entre una llamada a la biblioteca y la siguiente. Se guarda el valor ya
// interpretado: el texto deja de valer si otro hilo cambia la variable.
enum { ENV_SHARE, ENV_TRACE_SHARING, ENV_COPY, ENV_REPLAY, ENV_PROBE, ENV_TRACE, ENV_COUNT };
enum { SHARE_UNSET = -2 };
static _Thread_local struct {
    int depth;
    unsigned known;
    int value[ENV_COUNT];
} entorno;

void osir_rt_entorno(int dentro) {
    if (dentro) ++entorno.depth;
    else if (!--entorno.depth) entorno.known = 0;
}

static int read_share(void) {
    const char *s = getenv("OSIR_GPU_PERCENT");
    if (!s || !*s) return SHARE_UNSET;
    int n = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9') return -1;
        n = n * 10 + (*s - '0');
        if (n > 100) return -1;
    }
    return n;
}

static int env_value(int q) {
    if (entorno.known >> q & 1) return entorno.value[q];
    const char *s;
    int v = 0;
    switch (q) {
    case ENV_SHARE: v = read_share(); break;
    case ENV_TRACE_SHARING: v = (s = getenv("OSIR_TRACE_SHARING")) && !strcmp(s, "1"); break;
    case ENV_REPLAY: v = (s = getenv("OSIR_GPU_REPLAY")) && !strcmp(s, "1"); break;
    case ENV_COPY: v = (s = getenv("OSIR_GPU_MEMORY")) && !strcmp(s, "copy"); break;
    // 1 o 2, si es justo eso.
    case ENV_PROBE: v = (s = getenv("OSIR_DEVICE_PROBE")) && (*s == '1' || *s == '2') && !s[1] ? *s - '0' : 0; break;
    case ENV_TRACE: v = getenv("OSIR_TRACE_DEVICES") != NULL; break;
    }
    if (entorno.depth) {
        entorno.value[q] = v;
        entorno.known |= 1u << q;
    }
    return v;
}

static int gpu_percent(void) {
    int v = env_value(ENV_SHARE);
    return v == SHARE_UNSET ? policy_share : v;
}

static int64_t shared_loop(task *t, uint64_t rows, int percent) {
    int trace = env_value(ENV_TRACE_SHARING);
    uint64_t begin = trace ? now_ns() : 0;
    uint64_t suffix = rows * percent / 100;
    uint64_t prefix = rows - suffix;
    if (!suffix && !trace) return cpu_prefix(t, rows);
    job j = {.t=t, .start=prefix, .rows=suffix, .elapsed=begin, .trace=trace,
             .copy=env_value(ENV_COPY)};
    int locked = suffix && !pthread_mutex_trylock(&devices);
    int started = 0;
    const char *backend = "cpu";
    if (locked) {
#ifdef __APPLE__
        backend = "metal";
        if (!prefix) {
            launch(&j);
            started = 1;
        } else {
            started = !pthread_create(&j.thread, NULL, launch, &j);
        }
#elif defined(__linux__)
        backend = "cuda";
        started = cuda_ready(t->source) && !device_submit(0, &j);
#endif
    }
    if (!started) prefix = rows;
    int64_t np = 0;
    uint64_t cpu = 0, cpu_launch = 0, cpu_barrier = 0;
    if (trace && prefix) {
        cpu_trace c = {.t=t, .caller=pthread_self()};
        uint64_t start = now_ns();
        np = osir_rt_auto_parts(prefix, t->threads, t->grain, measured_part, &c);
        uint64_t end = now_ns();
        cpu = end - start;
        uint64_t entered = __atomic_load_n(&c.entered, __ATOMIC_RELAXED);
        cpu_launch = entered - start;
        cpu_barrier = end - (c.caller_done ? c.caller_done : entered);
    } else if (prefix) {
        np = cpu_prefix(t, prefix);
    }
    if (started) {
#ifdef __APPLE__
        if (prefix) pthread_join(j.thread, NULL);
#elif defined(__linux__)
        device_wait(0, &j);
#endif
        // No reduction, scan or compaction. Only the disjoint suffix
        // can have been written and the driver has finished using it.
        if (j.status) {
            uint64_t cpu_start = trace ? now_ns() : 0;
            if (prefix) t->worker(prefix, rows, np, t->ctx);
            else np = cpu_prefix(t, rows);
            if (trace) cpu += now_ns() - cpu_start;
            prefix = rows;
        }
    }
    if (policy_share > 0 && suffix) {
        if (prefix == rows) missed = 1;
        else sampled = 1;
    }
    if (locked) pthread_mutex_unlock(&devices);
    if (trace) {
        fprintf(stderr, "osir sharing backend=%s requested=%d cpu=%llu gpu=%llu fallback=%d "
                "shared=%llu resident=%llu upload=%llu download=%llu cpu_ns=%llu "
                "cpu_launch_ns=%llu cpu_barrier_ns=%llu prepare_ns=%llu launch_ns=%llu "
                "barrier_ns=%llu gpu_ns=%llu wall_ns=%llu\n",
                backend, percent, (unsigned long long)prefix, (unsigned long long)(rows-prefix),
                suffix && (!started || j.status), (unsigned long long)j.shared, (unsigned long long)j.resident,
                (unsigned long long)j.upload, (unsigned long long)j.download, (unsigned long long)cpu,
                (unsigned long long)cpu_launch, (unsigned long long)cpu_barrier,
                (unsigned long long)j.prepare_ns, (unsigned long long)j.launch_ns,
                (unsigned long long)j.barrier_ns, (unsigned long long)j.gpu_ns,
                (unsigned long long)(now_ns()-begin));
    }
    return np;
}

// Coste fijo de una llamada en cada acelerador: la menor duración vista de un trabajo
// caliente (lanzar, sincronizar, copiar los argumentos). Por debajo de eso, probarlo no
// puede ganar a la CPU.
static uint64_t device_floor[2];

extern void (*osir_rt_antes_cpu)(void);

static int64_t schedule_body(task *t, uint64_t m);

// Reparte el bucle. En Linux, lo que haya que hacer antes de tocar la CPU (traer lo que la GPU
// escribió en un lote) toma `devices`: va aquí, y no desde la parte de la CPU, que corre con el
// cerrojo ya tomado y se esperaría a sí misma.
static int64_t schedule(task *t, uint64_t m) {
#ifdef __linux__
    void (*antes)(void) = osir_rt_antes_cpu;
    if (antes && !cuda_traidos) {
        antes();
        void (*queda)(void) = osir_rt_antes_cpu; // tras un lote se quita solo; dentro de él, sigue
        osir_rt_antes_cpu = NULL;
        const int64_t parts = schedule_body(t, m);
        osir_rt_antes_cpu = queda;
        return parts;
    }
#endif
    return schedule_body(t, m);
}

static int64_t schedule_body(task *t, uint64_t m) {
    if (pthread_mutex_trylock(&devices)) return cpu_prefix(t, m);
    int enabled[2] = {0};
#ifdef __APPLE__
    pthread_once(&init, init_devices);
    enabled[0] = 1;
    enabled[1] = allow_neural && t->model != NULL;
#elif defined(__linux__)
    enabled[0] = !t->cpu && cuda_ready(t->source);
#endif
    if (t->cpu) {
        enabled[0] = providers[0] != NULL;
        enabled[1] = providers[1] != NULL;
    }
    uint64_t size_class = 0;
    for (uint64_t n = m; n > 1; n >>= 1) ++size_class;
    uint64_t key = (uintptr_t)t->source ^ t->dim;
    // Direccionamiento abierto: si dos bucles calientes comparten hueco y se pisan, cada
    // llamada empieza de cero (cuatro muestras en la CPU sola y vuelta a explorar), y cuáles
    // chocan depende de dónde se cargó la biblioteca. Solo se reutiliza un hueco con la
    // tabla llena.
    const unsigned home = (unsigned)((((key * UINT64_C(11400714819323198485)) >> 56) ^ size_class) % PROFILES);
    profile *p = NULL;
    for (unsigned k = 0; k < PROFILES && !p; ++k) {
        profile *c = &profiles[(home + k) % PROFILES];
        if (c->kernel == t->source && c->dim == t->dim && c->size_class == size_class) p = c;
        else if (!c->kernel) {
            p = c;
            *p = (profile){.kernel=t->source, .dim=t->dim, .size_class=size_class};
        }
    }
    if (!p) {
        p = &profiles[home];
        *p = (profile){.kernel=t->source, .dim=t->dim, .size_class=size_class};
    }
    // Las operaciones cortas suelen estar limitadas por memoria. Antes de
    // compilar un shader o un modelo, medir llamadas útiles con el pool caliente.
    // Los proveedores del producto con ABI compacta mantienen el sondeo inmediato.
    int probe = env_value(ENV_PROBE);
    // OSIR_DEVICE_PROBE=2: todos los dispositivos en cada llamada (pruebas).
    int force = probe == 2;
    int eager = t->cpu || probe;
    // Corto: la CPU sola tarda menos que lo que cuesta llamar al acelerador. Con un umbral
    // fijo de 250 µs, un gemv de 1 MB en la L4 (~0,3 ms en la CPU) quedaba a un lado u otro
    // según el ruido de las primeras medidas, y para siempre: 9 frente a 3 tokens/s entre
    // dos ejecuciones iguales de Qwen4. En Linux el umbral es el doble del coste fijo medido.
    double short_ns = 250000;
#ifdef __linux__
    if (device_floor[0]) short_ns = 2.0 * (double)device_floor[0];
#endif
    int short_job = !eager && (p->cpu_samples < 4 || p->cost[0]*m < short_ns);
    double base = p->rate[0] > 0 ? p->rate[0] : 1;
    double weight[2];
    unsigned candidates = 0;
    for (int i = 0; i < 2; ++i) {
        double r = p->rate[i + 1];
        // Muestra inicial y sondeo periódico de dispositivos lentos o fallidos.
        if (r <= 0 || r < base / 10) r = (force || r == 0 || p->calls % 32 == 0) ? base / 3 : 0;
        weight[i] = enabled[i] ? r : 0;
        if (weight[i]) candidates |= 1u << i;
    }
    unsigned selected = 0;
    // Cada 32 llamadas se vuelve a medir la CPU sola, salvo que ya se sepa que es mucho más
    // lenta que lo mejor medido: con una GPU 50 veces más rápida (un producto int4 de un
    // token en una L4), esa medida cuesta más que todo lo que podría ahorrar.
    int probe_cpu = p->calls % 32 == 2;
    if (probe_cpu && p->cost[0]) {
        double best = 0;
        for (unsigned mask = 1; mask <= candidates; ++mask)
            if ((mask & candidates) == mask && p->cost[mask] && (!best || p->cost[mask] < best)) best = p->cost[mask];
        if (best && p->cost[0] > 4 * best) probe_cpu = 0;
    }
    if (force) {
        selected = candidates;
    } else if (!short_job && !probe_cpu) {
        // Probar primero el conjunto completo. Después comparar únicamente
        // combinaciones posibles y volver a explorar si cambia la carga.
        if (p->calls % 32 == 0 || !p->cost[candidates]) {
            selected = candidates;
        } else {
            for (unsigned mask=1; mask<=candidates; ++mask) {
                if ((mask & candidates) != mask) continue;
                if (!p->cost[mask]) { selected = mask; break; }
                if (!p->cost[selected] || p->cost[mask] < p->cost[selected]) selected = mask;
            }
        }
    }
    double total = base;
    for (int i=0; i<2; ++i) {
        if (!(selected & (1u << i))) weight[i] = 0;
        total += weight[i];
    }
    ++p->calls;
    uint64_t wall = now_ns();
    job jobs[2] = {0};
    uint64_t left = m;
    for (int i = 0; i < 2; ++i) {
        uint64_t n = (uint64_t)(m * (weight[i] / total)) & ~(uint64_t)15;
        if (!n || n >= left) continue;
        uint64_t start = left - n;
        if (t->chunk) {
            start = ((start + t->chunk - 1)/t->chunk)*t->chunk;
            if (start >= left) continue;
            n = left-start;
        }
        job *j = &jobs[i];
        *j = (job){.t=t, .device=i, .start=start, .rows=n, .elapsed=now_ns()};
#if defined(__linux__) || defined(__APPLE__)
        if (device_submit(i, j)) j->rows = 0;
#else
        if (pthread_create(&j->thread, NULL, launch, j)) j->rows = 0;
#endif
        else left = start;
    }
    unsigned mask = (jobs[0].rows ? 1u : 0u) | (jobs[1].rows ? 2u : 0u);
    int cold = (jobs[0].rows && !p->warm[0]) || (jobs[1].rows && !p->warm[1]);
    uint64_t begin = now_ns();
    int64_t np = cpu_prefix(t, left);
    p->rate[0] = update(p->rate[0], left, now_ns() - begin);
    // Orden creciente de intervalos, independientemente del orden de terminación.
    for (int i = 1; i >= 0; --i) {
        job *j = &jobs[i];
        if (!j->rows) continue;
#if defined(__linux__) || defined(__APPLE__)
        device_wait(i, j);
#else
        pthread_join(j->thread, NULL);
#endif
        if (j->status) {
            if (t->cpu)
                t->cpu(t->q, t->db+j->start*t->dim, t->out+j->start, j->rows, t->dim);
            else if (t->chunk) {
                for (uint64_t s=j->start; s<m; s+=t->chunk)
                    t->worker(s, s+t->chunk < m ? s+t->chunk : m, s/t->chunk, t->ctx);
            } else
                t->worker(j->start, j->start+j->rows, np, t->ctx);
            left += j->rows;
            j->rows = 0;
            p->rate[i + 1] = -1;
        } else {
            if (t->merge) memcpy((char *)t->parts + np*t->stride, &j->partial, t->stride);
            // La compilación JIT no debe penalizar la velocidad en caliente.
            if (!j->cold) p->rate[i+1] = p->warm[i] ? update(p->rate[i+1], j->rows, j->elapsed) : 0;
            if (!j->cold && p->warm[i] && (!device_floor[i] || j->elapsed < device_floor[i])) device_floor[i] = j->elapsed;
            p->warm[i] = 1;
        }
        if (t->merge) ++np;
    }
    cold = cold || jobs[0].cold || jobs[1].cold;
    double cost = (double)(now_ns()-wall)/m;
    double *metric = &p->cost[mask];
    if (!mask && p->cpu_samples < 4) ++p->cpu_samples;
    if (!cold && (mask || eager || p->cpu_samples > 1))
        *metric = *metric ? 0.75*(*metric) + 0.25*cost : cost;
    if (env_value(ENV_TRACE) || (t->cpu && getenv("OSIR_TRACE_DOT")))
        fprintf(stderr, "osir %s dim=%llu cpu=%llu gpu=%llu npu=%llu\n",
                t->cpu ? "dot" : t->merge ? "reduce" : t->chunk ? "compact" : "loop", (unsigned long long)t->dim,
                (unsigned long long)left, (unsigned long long)jobs[0].rows, (unsigned long long)jobs[1].rows);
    pthread_mutex_unlock(&devices);
    return np;
}

void osir_rt_dot(const float *q, const float *db, float *out, uint64_t m, uint64_t d, cpu_fn cpu, int relu) {
#ifdef __APPLE__
    if (lote_suelto) lote_vaciar();
#endif
    if (solo_cpu || m < 256 || !d || m > SIZE_MAX / sizeof(float) / d || m*d < (1u << 20)) {
        cpu(q, db, out, m, d);
        return;
    }
    task t = {.cpu=cpu, .q=q, .db=db, .out=out, .dim=d, .relu=relu, .source=relu ? "dot_relu" : NULL};
    schedule(&t,m);
}

// OSIR_GPU_REPLAY=1, solo para diagnóstico. Un lanzamiento suelto tiene
// entradas inmutables y salidas privadas. Incluye máscara, parciales y contadores.
typedef unsigned long long replay_ptr;
typedef int (*replay_read)(void *, replay_ptr, size_t);
typedef int (*replay_write)(replay_ptr, const void *, size_t);
typedef struct replay_slot {
    struct replay_slot *next;
    replay_ptr ptr;
    size_t bytes, arg;
    unsigned char data[]; // imagen inicial, resultado de referencia, nueva lectura
} replay_slot;

static void replay_error(void) {
    fprintf(stderr, "OSIR_GPU_REPLAY: no se pudo completar la comprobación de la GPU\n");
    abort();
}

static int replay_mutable(buffer a) {
    return a.kind == OUTPUT || a.kind == TRAP || a.kind == PARTIAL || ES_CUENTA(a);
}

static void replay_save(replay_slot **list, size_t i, replay_ptr ptr, size_t n, replay_read read_bytes) {
    if (!n) return;
    // En un tramo varios núcleos suelen escribir el mismo temporal.
    for (replay_slot *s = *list; s; s = s->next)
        if (s->ptr == ptr && s->bytes == n) return;
    if (n > (SIZE_MAX - sizeof(replay_slot)) / 3) replay_error();
    replay_slot *s = malloc(sizeof(*s) + n * 3);
    if (!s || read_bytes(s->data, ptr, n)) replay_error();
    s->ptr = ptr;
    s->bytes = n;
    s->arg = i;
    s->next = *list;
    *list = s;
}

static void replay_check(replay_slot *list, int pass, replay_read read_bytes, replay_write write_bytes, const char *source) {
    for (replay_slot *s = list; s; s = s->next) {
        size_t n = s->bytes;
        unsigned char *first = s->data + n, *again = first + n;
        if (read_bytes(pass ? again : first, s->ptr, n)) replay_error();
        if (pass && memcmp(first, again, n)) {
            size_t pos = 0;
            while (pos < n && first[pos] == again[pos]) ++pos;
            const char *name;
            int len = fuente_nombre(source, &name);
            fprintf(stderr, "OSIR_GPU_REPLAY: %.*s cambia en argumento %zu byte %zu, repetición %d\n",
                    len, name, s->arg, pos, pass + 1);
            abort();
        }
    }
    // Ninguna restauración puede pisar el resultado de una vista solapada
    // antes de que también la hayamos comparado.
    if (pass < 2) for (replay_slot *s = list; s; s = s->next)
        if (write_bytes(s->ptr, s->data, s->bytes)) replay_error();
}

static void replay_free(replay_slot *list) {
    while (list) {
        replay_slot *next = list->next;
        free(list);
        list = next;
    }
}

// Modo lote: entre osir_rt_lote_inicio y osir_rt_lote_fin, cada bucle que la GPU puede
// hacer entero se encola sin esperar (en el Mac, en un solo command buffer) y el host no
// vuelve a ver los datos hasta el final. Para pasos de inferencia en los que cada núcleo
// lee lo que escribió el anterior: cientos de lanzamientos sin una sincronización por
// núcleo. Lo que no se puede encolar (reducciones con parciales, par_compact, el producto
// escalar de ABI corta, un bucle sin código de GPU) vacía antes la cola y sigue por el
// camino de siempre, así que el orden se respeta. El llamador promete que entre medias
// solo lee o escribe esos buffers dentro de bucles (nunca desde el host), que siguen vivos
// hasta osir_rt_lote_fin y que lo llama un solo hilo. Una trampa o un subnormal en la GPU
// no se repite en la CPU como en una llamada suelta: lo dice osir_rt_lote_fin (-1) y el
// llamador repite el trabajo sin lote, desde un estado que no haya pisado.
static int lote, lote_pendiente, lote_fallo;
static int lote_en_marcha; // tras osir_rt_lote_empieza

// Si hay un lote abierto. Lo pregunta un producto que en la CPU iría por bloques: en medio de un lote, la GPU tendría que esperarlo.
int osir_rt_en_lote(void) { return lote; }

// A batch can outlive the caller's stack. Never create a temporary resident
// there. Returning NULL also leaves overlapping host registrations untouched.
const void *osir_rt_device_borrow(const void *ptr, int64_t n, uint64_t stride) {
    if (lote || lote_suelto || n <= 0 || !stride || (uint64_t)n > UINT64_MAX / stride) return NULL;
    return osir_rt_residente(ptr, (uint64_t)n * stride) == 0 ? ptr : NULL;
}
#ifdef __APPLE__
static uint64_t lote_kernels, lote_cpu, lote_barreras;
#endif

static void lote_vaciar(void) {
    if (!lote_pendiente) {
#ifdef __APPLE__
        lote_suelto = 0;
        if (!lote) osir_rt_antes_cpu = NULL;
#endif
        return;
    }
    lote_pendiente = 0;
#ifdef __APPLE__
    pthread_mutex_lock(&devices);
    if (metal_flush()) {
        lote_fallo = 1;
        if (!lote) lote_suelto_fallo = 1;
    }
    pthread_mutex_unlock(&devices);
    lote_suelto = 0;
    if (!lote) osir_rt_antes_cpu = NULL;
#elif defined(__linux__)
    pthread_mutex_lock(&devices);
    if (cuda_flush()) lote_fallo = 1;
    pthread_mutex_unlock(&devices);
#endif
}

OBS(
static void obs_antes_cpu(void) {
    if (!obs_dicho) obs_a_la_cpu(NULL, "el bucle no tiene código de GPU");
    lote_vaciar();
})

// La GPU que usan los bucles: su nombre (cortado a `cap` bytes, con el cero final), la memoria
// libre ahora y la total, en bytes. 0 si hay GPU; -1 si no. Un dato que el driver no da queda a
// cero o vacío. Sirve para saber si un modelo cabe antes de subirlo.
int osir_rt_gpu(char *nombre, uint64_t cap, uint64_t *libre, uint64_t *total) {
    int status = -1;
    if (cap) *nombre = 0;
    *libre = *total = 0;
    pthread_mutex_lock(&devices);
#ifdef __APPLE__
    status = metal_gpu(nombre, cap, libre, total);
#elif defined(__linux__)
    status = cuda_gpu(nombre, cap, libre, total);
#endif
    pthread_mutex_unlock(&devices);
    return status;
}

uint64_t osir_rt_gpu_query(int32_t q) {
#ifdef __APPLE__
    if (q == 8) {
        static int cached_nax = -1;
        int v = __atomic_load_n(&cached_nax, __ATOMIC_RELAXED);
        if (v >= 0) return (uint64_t)v;
        v = metal_nax_disponible() ? 1 : 0;
        __atomic_store_n(&cached_nax, v, __ATOMIC_RELAXED);
        return (uint64_t)v;
    }
#endif
    uint64_t libre, total;
    if (osir_rt_gpu(NULL, 0, &libre, &total)) return 0;
    switch (q) {
        case 4: return 1;
        case 5: return total;
        case 6: return libre;
#ifdef __APPLE__
        case 7: return metal_unified();
        case 8: return metal_nax_disponible();
#endif
        case 9: return (uint64_t)metal_nax_caps_public();
        default: return 0;
    }
}

// 0 si el modo lote está disponible (Metal, o CUDA en Linux); -1 si no (todo sigue igual).
int osir_rt_lote_inicio(void) {
#ifdef __APPLE__
    if (lote) return 0;
    if (lote_en_marcha) return -1;
    if (lote_suelto) {
        lote_suelto = 0;
        lote = 1;
        osir_rt_antes_cpu = lote_vaciar;
        OBS(osir_rt_antes_cpu = obs_antes_cpu;)
        return 0;
    }
    lote = 1;
    lote_fallo = lote_suelto_fallo;
    lote_suelto_fallo = 0;
    lote_kernels = lote_cpu = lote_barreras = 0;
    lote_enc_s = 0.0;
    lote_trace = getenv("OSIR_TRACE_LOTE") != NULL;
    osir_rt_antes_cpu = lote_vaciar;
    OBS(osir_rt_antes_cpu = obs_antes_cpu;)
    return 0;
#elif defined(__linux__)
    return cuda_batch_begin();
#else
    return -1;
#endif
}

// Hilos por bloque de CUDA en los lotes que se abran después: 32, 64, 128 o 256. Con cualquier otro
// número, los 256 de siempre. No cambia los resultados; en el Mac no hace nada.
void osir_rt_lote_bloque(uint32_t hilos) {
#ifdef __linux__
    cuda_ask_block(hilos);
#else
    (void)hilos;
#endif
}

// Encola en el lote abierto un núcleo de CUDA que no sale de un bucle de OSIR: PTX con una función
// `osir_loop`, que empieza por «// osir-ptx\n» y vive hasta que acaba el programa (el módulo se guarda por
// su dirección). `hilos` en total, en bloques de `bloque`. Un argumento con `bytes` 0 va por valor, en 64 bits;
// los demás son memoria residente del host, alineada a 16, y `escribe` lleva un bit por cada uno que el
// núcleo escribe. No lleva trampa: quien llama responde de los límites. 0 si queda encolado; -1, sin haber
// hecho nada, si no se puede (sin lote abierto o sin CUDA, memoria no residente). Con `hilos` 0 solo lo compila
// para la tarjeta, con lote o sin él: la primera vez que se usa uno son décimas de segundo.
int osir_rt_lote_nucleo(const char *fuente, uint32_t hilos, uint32_t bloque, const uint64_t *args,
                        const uint64_t *bytes, uint32_t n, uint32_t escribe) {
#ifdef __linux__
    if (!lote && hilos) return -1;
    pthread_mutex_lock(&devices);
    const int status = cuda_enqueue_nucleo(fuente, hilos, bloque, args, bytes, n, escribe);
    pthread_mutex_unlock(&devices);
    if (!status && hilos) lote_pendiente = 1;
    return status;
#else
    (void)fuente, (void)hilos, (void)bloque, (void)args, (void)bytes, (void)n, (void)escribe;
    return -1;
#endif
}

// Lo que runtime/osir_io.c necesita de un lote abierto: que la red o el disco traigan datos mientras la GPU
// calcula lo que no depende de ellos (spec/io.md §3.6). osirc lo define solo en los programas que abren lotes y
// además leen o se reúnen en segundo plano; en los demás no queda nada. Todas, salvo _alcanza, _espera y
// _responde, las llama el hilo del programa.
#ifdef OSIR_IO_TANDA
int osir_rt_tanda(void) { return lote; }

// Que la GPU empiece ya con lo encolado, sin esperarla.
void osir_rt_tanda_empuja(void) {
    pthread_mutex_lock(&devices);
#ifdef __APPLE__
    metal_corta();
#elif defined(__linux__)
    if (lote_pendiente) (void)cuda_send();
#endif
    pthread_mutex_unlock(&devices);
}

// Espera a la GPU y deja en el host los `n` bytes de `p` que haya escrito.
void osir_rt_tanda_vacia(const void *p, uint64_t n) {
    lote_vaciar();
    osir_rt_residente_trae(p, n);
}

#ifndef __APPLE__
// Con CUDA la GPU lee su propia copia: el host puede escribir en la suya sin esperarla. Y no hay cómo avisar
// desde un kernel sin soltar la cola, así que las reuniones van desde el host.
void *osir_rt_tanda_marca(void) { return NULL; }
void osir_rt_tanda_alcanza(void *m) { (void)m; }
int osir_rt_tanda_sale(uint8_t *p, uint64_t lo, uint64_t hi, uint64_t de, uint64_t n, int primera, uint32_t *turno) {
    (void)p, (void)lo, (void)hi, (void)de, (void)n, (void)primera, (void)turno;
    return -1;
}
int osir_rt_tanda_entra(uint32_t turno, uint8_t *p, uint64_t lo, uint64_t hi, uint64_t de, uint64_t n) {
    (void)turno, (void)p, (void)lo, (void)hi, (void)de, (void)n;
    return -1;
}
int osir_rt_tanda_espera(uint32_t turno) { return (void)turno, -1; }
void osir_rt_tanda_responde(uint32_t turno) { (void)turno; }
int osir_rt_tanda_tarde(void) { return 0; }
#endif
#endif

// Con reuniones de por medio, todos los equipos aceptan el lote o ninguno (osir_io.c).
#if defined(OSIR_IO_TANDA) && defined(OSIR_IO_NODES)
int osir_io_tanda_fin(int mal);
void osir_io_tanda_sin_gpu(void);
static int lote_sin_gpu;

// En vez de osir_rt_lote_inicio, para un equipo sin GPU que se reúne con otros que abren un lote: los bucles y las
// reuniones van como fuera de él, y osir_rt_lote_fin se pone de acuerdo con los demás. -1 si ya hay uno abierto.
int osir_rt_lote_sin_gpu(void) {
    if (lote || lote_suelto) return -1;
    osir_io_tanda_sin_gpu();
    lote_sin_gpu = 1;
    return 0;
}
#else
#define osir_io_tanda_fin(mal) (mal)
enum { lote_sin_gpu = 0 };
#endif

// Espera lo encolado y sale del modo lote. 0 si todo fue bien; -1 si algún kernel
// atrapó, dio un subnormal o falló: los resultados del lote no valen.
int osir_rt_lote_fin(void) {
    if (lote_en_marcha) lote = 1, lote_en_marcha = 0;
#ifdef __APPLE__
    if (lote_suelto) lote = 1, lote_suelto = 0;
#endif
    if (!lote) {
        if (!lote_sin_gpu) {
#ifdef __APPLE__
            if (lote_suelto_fallo) {
                lote_suelto_fallo = 0;
                return -1;
            }
#endif
            return 0;
        }
#if defined(OSIR_IO_TANDA) && defined(OSIR_IO_NODES)
        lote_sin_gpu = 0;
#endif
        return osir_io_tanda_fin(0);
    }
#ifdef __linux__
    return osir_io_tanda_fin(cuda_batch_end());
#endif
    lote_vaciar();
    lote = 0;
    osir_rt_antes_cpu = NULL;
#ifdef __APPLE__
    lote_suelto_fallo = 0;
    if (lote_trace)
        fprintf(stderr, "osir lote: %llu kernels en la GPU (%.3f ms de GPU, %.3f ms de codificacion, %llu barreras), %llu en la CPU%s\n",
                (unsigned long long)lote_kernels, lote_gpu_s * 1e3, lote_enc_s * 1e3, (unsigned long long)lote_barreras, (unsigned long long)lote_cpu, lote_fallo ? ", FALLO" : "");
#endif
    return osir_io_tanda_fin(lote_fallo ? -1 : 0);
}

// En vez de osir_rt_lote_fin, cuando lo que se ha encargado no hace falta aún: la GPU empieza y el programa sigue con lo suyo, sin
// lote. El siguiente osir_rt_lote_inicio va detrás, y su osir_rt_lote_fin espera por los dos: si algo salió mal, lo dice él, y ya
// no se sabe en cuál. Hasta entonces el host no puede leer esos buffers directamente, solo dentro de bucles o tras osir_rt_residente_trae.
// Con CUDA o Metal, sin reuniones entre equipos, suelta sin esperar; en el resto espera como osir_rt_lote_fin.
int osir_rt_lote_suelta(void) {
#if defined(__linux__) && !(defined(OSIR_IO_TANDA) && defined(OSIR_IO_NODES))
    if (lote) return cuda_batch_loose();
#elif defined(__APPLE__) && !(defined(OSIR_IO_TANDA) && defined(OSIR_IO_NODES))
    if (lote) {
        int obs_gpu = 0;
        OBS(obs_gpu = osir_obs_gpu_mira();)
        if (lote_fallo || obs_gpu) return osir_rt_lote_fin();
        if (lote_pendiente) {
            pthread_mutex_lock(&devices);
            metal_corta();
            pthread_mutex_unlock(&devices);
            lote_suelto = 1;
        } else {
            osir_rt_antes_cpu = NULL;
        }
        lote = 0;
        return 0;
    }
#endif
    return osir_rt_lote_fin();
}

// Que la GPU empiece ya con el lote y el programa siga con la CPU, sin lote. osir_rt_lote_fin espera y dice cómo ha ido; hasta entonces
// nadie puede tocar lo que usan esos bucles ni abrir otro lote. 0 si ha empezado; -1, sin haber hecho nada, si no hay lote o no es Metal.
int osir_rt_lote_empieza(void) {
#ifdef __APPLE__
    if (lote_suelto) lote_vaciar();
    if (!lote || lote_sin_gpu) return -1;
    pthread_mutex_lock(&devices);
    metal_corta();
    pthread_mutex_unlock(&devices);
    lote = 0;
    lote_en_marcha = 1;
    osir_rt_antes_cpu = NULL;
    return 0;
#else
    return -1;
#endif
}

// Si la GPU ha acabado lo que empezó osir_rt_lote_empieza: 1, o 0 si sigue. No espera. Sin nada en marcha, 1.
int osir_rt_lote_acabado(void) {
    int si = 1;
#ifdef __APPLE__
    if (!lote_en_marcha) return 1;
    pthread_mutex_lock(&devices);
    si = metal_acabado();
    pthread_mutex_unlock(&devices);
#endif
    return si;
}

// Nombre de la función de un bucle, del comentario "in `nombre`" de su código de GPU.
static __attribute__((unused)) int fuente_nombre(const char *source, const char **nombre) {
    const char *q = source ? strstr(source, "in `") : NULL;
    int n = 0;
    while (q && q[4 + n] && q[4 + n] != '`' && n < 60) ++n;
    *nombre = q ? q + 4 : "";
    return n;
}

// OSIR_GRABA=dir (con osir_rt_lote_inicio): en vez de encolar en la GPU, ejecuta cada bucle
// del lote en la CPU y guarda, para las dos primeras llamadas de cada función, sus
// argumentos (N.argI), la descripción (N.txt: función, filas y tipo y tamaño de cada
// argumento) y el resultado (N.esperado). tools/cuda_emu_replay.py los repite con el
// emulador de CUDA: comprueba los kernels de CUDA con los datos reales de un modelo.
static __attribute__((unused)) int graba(task *t, uint64_t rows) {
    static const char *dir = (const char *)1;
    static unsigned total;
    static char vistos[64][64];
    static unsigned veces[64], nvistos;
    if (dir == (const char *)1) dir = getenv("OSIR_GRABA");
    if (!dir) return 0;
    const char *nom;
    int n = fuente_nombre(t->source, &nom);
    unsigned v = 0;
    while (v < nvistos && (strncmp(vistos[v], nom, n) || vistos[v][n])) ++v;
    if (v == nvistos && nvistos < 64) { snprintf(vistos[v], 64, "%.*s", n, nom); ++nvistos; }
    int guarda = v < 64 && veces[v]++ < 2;
    uint64_t quedan = 64u << 20;
    for (uint64_t i=0; i<t->count; ++i) {
        buffer a = t->args[i];
        if (a.kind > OUTPUT) continue;
        uint64_t len = a.kind == FULL ? a.len : rows;
        if (!a.size || len > quedan / a.size) { guarda = 0; break; }
        quedan -= len * a.size;
    }
    char p[1024];
    FILE *d = NULL;
    unsigned id = total;
    if (guarda) {
        ++total;
        snprintf(p, sizeof p, "%s/%04u.txt", dir, id);
        d = fopen(p, "w");
        if (d) fprintf(d, "%.*s %llu\n", n, nom, (unsigned long long)rows);
    }
    for (uint64_t i=0; d && i<t->count; ++i) {
        buffer a = t->args[i];
        uint32_t r32 = (uint32_t)rows, cero = 0;
        const void *src = a.kind == COUNT ? (const void *)&r32 : a.kind == TRAP ? (const void *)&cero : a.ptr;
        size_t len = a.kind == FULL ? a.len * a.size : a.kind <= OUTPUT ? rows * a.size : a.kind == COUNT || a.kind == TRAP ? 4 : a.size;
        fprintf(d, "%llu %u %u\n", (unsigned long long)i, a.kind, a.size);
        snprintf(p, sizeof p, "%s/%04u.arg%llu", dir, id, (unsigned long long)i);
        FILE *f = fopen(p, "wb");
        if (f) { fwrite(src, 1, len, f); fclose(f); }
    }
    if (d) fclose(d);
    t->worker(0, (int64_t)rows, 0, t->ctx);
    for (uint64_t i=0; guarda && i<t->count; ++i) {
        if (t->args[i].kind != OUTPUT) continue;
        snprintf(p, sizeof p, "%s/%04u.esperado%llu", dir, id, (unsigned long long)i);
        FILE *f = fopen(p, "wb");
        if (f) { fwrite(t->args[i].ptr, 1, rows * t->args[i].size, f); fclose(f); }
    }
    return 1;
}

// Una llamada de osirc run, en un proceso sin caché ni lotes. La copia se
// hace antes del reparto, también para los bucles pequeños que irían a la CPU.
static const char *ablacion;
__attribute__((constructor)) static void mira_ablacion(void) {
    if (getenv("OSIR_GRABA")) ablacion = getenv("OSIRC_ABLACION");
}

// Valores de `bytes` sin modelo detrás. BLOQUES es un `par_blocks`: escribe encima de lo que lee, así que no se
// puede repetir en la CPU una parte que falle en la GPU, y fuera de un lote va entero a la CPU.
enum { BLOQUES = 4 };

int64_t osir_rt_loop(int64_t rows, int64_t threads, int64_t grain, part_fn fn, void *ctx,
                     buffer *args, uint64_t count, const char *source, void *parts,
                     merge_fn merge, const unsigned char *model, uint64_t bytes, int64_t threshold, uint64_t width) {
    OBS(__attribute__((cleanup(obs_sale), unused)) int obs_bucle = 0;)

    task t = {.worker=fn, .ctx=ctx, .threads=threads, .grain=grain, .source=source,
              .args=args, .count=count, .parts=parts, .merge=merge, .model=model, .bytes=bytes, .dim=width};
#ifdef __APPLE__
    if (lote) {
        if (rows <= 0) return 0;
        int ok = !parts && !merge && bytes != 3 && source && rows <= UINT32_MAX-255;
        for (uint64_t i=0; ok && i<count; ++i) {
            buffer a = args[i];
            if (a.kind <= OUTPUT && (a.len > SIZE_MAX / a.size || (a.kind != FULL && a.len < (uint64_t)rows))) ok = 0;
        }
        if (ok && graba(&t, (uint64_t)rows)) return 0;
        if (ok) {
            uint64_t t0 = lote_trace ? now_ns() : 0;
            pthread_mutex_lock(&devices);
            OBS(obs_porque = NULL;)
            ok = !metal_encode(&t, (uint64_t)rows);
            pthread_mutex_unlock(&devices);
            if (lote_trace) lote_enc_s += (double)(now_ns() - t0) * 1e-9;
            if (ok) {
                lote_pendiente = 1;
                ++lote_kernels;
                // OSIR_LOTE_DEPURA=1: espera cada kernel y dice cuál falla.
                static int depura = -1;
                if (depura < 0) depura = getenv("OSIR_LOTE_DEPURA") != NULL;
                if (lote_muestras == MAX_MUESTRAS_METAL) lote_vaciar();
                else if (depura && !lote_muestras) {
                    int antes = lote_fallo;
                    lote_vaciar();
                    const char *nom;
                    int n = fuente_nombre(source, &nom);
                    // OSIR_LOTE_TIEMPOS=1: tiempo de GPU de cada kernel.
                    if (getenv("OSIR_LOTE_TIEMPOS"))
                        fprintf(stderr, "osir kernel %.*s %llu %.4f\n", n, nom, (unsigned long long)rows, lote_gpu_s * 1e3);
                    if (lote_fallo && !antes)
                        fprintf(stderr, "osir lote: falla el kernel %llu (%.*s) con trampa %#x\n",
                                (unsigned long long)lote_kernels, n, nom, lote_trap_bits);
                }
                return 0;
            }
        }
        OBS(obs_a_la_cpu(source, obs_motivo(&t, rows)); obs_dicho = 1;)
        lote_vaciar();
        ++lote_cpu;
    } else if (lote_suelto) {
        lote_vaciar();
    }
#elif defined(__linux__)
    int64_t done;
    if (cuda_batch_loop(&t, rows, threshold, &done)) return done;
    // Fuera de él ya está en el host lo que toca este bucle: que no se traiga lo demás.
    if (osir_rt_antes_cpu == cuda_cpu_after_batch && !cuda_traidos && source && rows > 0) {
        cuda_traidos = 1;
        done = osir_rt_loop(rows, threads, grain, fn, ctx, args, count, source, parts, merge, model, bytes, threshold, width);
        cuda_traidos = 0;
        return done;
    }
#endif
    if (parts && !merge) {
        t.chunk = osir_rt_chunk(rows,threads,grain);
        t.rows = rows;
    }
    if (ablacion && !lote && !parts && !merge && source && rows > 0 && rows <= UINT32_MAX-255) {
        const char *nom;
        int n = fuente_nombre(source, &nom);
        if (n && strlen(ablacion) == (size_t)n && !memcmp(nom, ablacion, n)) {
            for (uint64_t i = 0; i < count; ++i)
                if (args[i].kind > TRAP || ((args[i].kind == INPUT || args[i].kind == OUTPUT) &&
                    args[i].len < (uint64_t)rows)) return cpu_prefix(&t, rows);
            if (graba(&t, (uint64_t)rows)) return 0;
        }
    }
    if (solo_cpu || (!model && bytes == BLOQUES)) return cpu_prefix(&t, rows);
    // Pocas filas pero largas (un gemv de 2048 × 4096: `width` es el largo del fold) también
    // dan trabajo de sobra a la GPU: en CUDA cuenta filas × ancho frente a 64 por fila del umbral;
    // en Apple (JUNTAS=8, 4 filas/warp -> 32 filas/grupo, memoria unificada sin copia) exige al menos
    // 32 filas y 256 por fila del umbral (1 M de operaciones, igual que el umbral de `bytes == 3`).
#ifdef __linux__
    int wide = width > 1 && rows >= 32 && (uint64_t)rows * width >= (uint64_t)threshold * 64;
#elif defined(__APPLE__)
    int wide = width > 1 && rows >= 32 && threshold > 0
        && width >= ((uint64_t)threshold * 256 + (uint64_t)rows - 1) / (uint64_t)rows;
#else
    int wide = 0;
#endif
    // Only independent maps and par_for. Batch dispatch, compact, partials
    // and the short dot ABI have their own synchronization contracts.
    int share = rows > 0 && !parts && !merge && source && bytes != 3 ? gpu_percent() : -1;
    if ((rows < threshold && !wide && share < 0) || rows > UINT32_MAX-255) return cpu_prefix(&t,rows);
    for (uint64_t i=0; i<count; ++i) {
        buffer a = args[i];
        if (a.kind == PARTIAL) t.stride = a.size;
        if (a.kind <= OUTPUT && (a.len > SIZE_MAX / a.size ||
            ((a.kind == INPUT || (a.kind == OUTPUT && !t.chunk)) && a.len < (uint64_t)rows))) return cpu_prefix(&t,rows);
    }
    // Descriptor corto del fold de producto: índices de query, matriz y dimensión.
    // Si la forma no cabe, ejecutar el worker con sus comprobaciones originales.
    if (bytes == 3) {
        buffer q = args[model[0]], db = args[model[1]];
        uint64_t d = *(const uint64_t *)args[model[2]].ptr;
        if (!d || d > q.len || (uint64_t)rows > db.len / d ||
            d*(uint64_t)rows < (1u<<20)) return cpu_prefix(&t,rows);
        t.dim = d;
        t.q = q.ptr;
        t.db = db.ptr;
        t.out = args[0].ptr;
    }
    if (share >= 0) return shared_loop(&t, (uint64_t)rows, share);
    return schedule(&t,rows);
}

// One library-owned snapshot. Only synchronous read-only descriptors can
// point here. The CPU context always refers to the current caller's inputs.
static pthread_mutex_t snapshot_lock = PTHREAD_MUTEX_INITIALIZER;
static void *snapshot;
static size_t snapshot_size;

static void snapshot_drop(void) {
    if (snapshot) {
        osir_rt_residente_suelta(snapshot);
        free(snapshot);
        snapshot = NULL;
        snapshot_size = 0;
    }
}

void osir_rt_device_trim(void) {
    pthread_mutex_lock(&snapshot_lock);
    snapshot_drop();
    pthread_mutex_unlock(&snapshot_lock);
}

__attribute__((destructor)) static void release_snapshot(void) {
    osir_rt_device_trim();
}

static int overlap(const void *p, size_t n, const void *q, size_t m) {
    uintptr_t a=(uintptr_t)p, b=(uintptr_t)q;
    return a <= b ? b-a < n : a-b < m;
}

static int64_t snapshot_loop(int64_t rows, int64_t threads, int64_t grain, part_fn fn, void *ctx,
                         buffer *args, uint64_t count, const char *source, void *parts,
                         merge_fn merge, const unsigned char *model, uint64_t bytes,
                         int64_t threshold, uint64_t width, uint64_t limit) {
    size_t chosen = count, n = 0;
    if (!limit || solo_cpu || lote || lote_suelto || rows <= 0 || !source || parts || merge || bytes == 3) goto bypass;
    int share = gpu_percent();
    if (!share || (share < 0 && rows < threshold) || env_value(ENV_COPY)) goto bypass;
    for (size_t i=0; i<count; ++i) {
        buffer b = args[i];
        if (b.kind > OUTPUT) continue;
        if (!b.size || b.len > SIZE_MAX / b.size || !b.ptr) goto bypass;
        size_t len = b.size * b.len;
        if (b.kind != OUTPUT && len > n && len <= limit) { chosen=i; n=len; }
    }
    if (!n || !osir_rt_gpu_query(4) || pthread_mutex_trylock(&snapshot_lock)) goto bypass;
    void *borrowed = args[chosen].ptr;
    for (size_t i=0; i<count; ++i)
        if (args[i].kind == OUTPUT && overlap(borrowed,n,args[i].ptr,args[i].size*args[i].len))
            goto unlock;
    // Never shadow a manually registered region or its device-side writes.
    int registered = 0;
    pthread_mutex_lock(&devices);
    for (size_t i=0; i<resident_count; ++i)
        if (overlap(borrowed,n,residents[i].ptr,residents[i].bytes)) { registered=1; break; }
    pthread_mutex_unlock(&devices);
    if (registered) goto unlock;
    if (snapshot_size != n) {
        snapshot_drop();
        void *owned = malloc(n);
        if (!owned || osir_rt_residente(owned,n)) { free(owned); goto unlock; }
        snapshot = owned;
        snapshot_size = n;
        memcpy(snapshot,borrowed,n);
    } else if (memcmp(snapshot,borrowed,n)) {
        memcpy(snapshot,borrowed,n);
        osir_rt_residente_cambia(snapshot,n);
    }
    args[chosen].ptr = snapshot;
    int64_t result = osir_rt_loop(rows,threads,grain,fn,ctx,args,count,source,parts,merge,model,bytes,threshold,width);
    args[chosen].ptr = borrowed;
    pthread_mutex_unlock(&snapshot_lock);
    return result;
unlock:
    pthread_mutex_unlock(&snapshot_lock);
bypass:
    return osir_rt_loop(rows,threads,grain,fn,ctx,args,count,source,parts,merge,model,bytes,threshold,width);
}

int64_t osir_rt_loop_cached(int64_t rows, int64_t threads, int64_t grain, part_fn fn, void *ctx,
                         buffer *args, uint64_t count, const char *source, void *parts,
                         merge_fn merge, const unsigned char *model, uint64_t bytes,
                         int64_t threshold, uint64_t width, uint64_t limit, int percent) {
    int previous = policy_share;
    policy_share = percent;
    int64_t result = snapshot_loop(rows,threads,grain,fn,ctx,args,count,source,parts,merge,model,bytes,threshold,width,limit);
    policy_share = previous;
    return result;
}

// ReLU en su sitio. El bloque Metal solo toca la salida al completar el comando.
// Se conservan -0, NaN y subnormales sin redondeo de Core ML.
typedef struct { float *values; void (*run)(float *, int64_t); } relu_ctx;

static void relu_range(int64_t start, int64_t end, int64_t part, void *ctx) {
    (void)part;
    relu_ctx *r = ctx;
    r->run(r->values+start,end-start);
}

void osir_rt_relu(float *values, int64_t rows, int64_t threads, void (*run)(float *, int64_t)) {
    static const char relu_src[] =
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void osir_loop(device const uint* x [[buffer(0)]], device uint* y [[buffer(1)]],"
        "constant uint& n [[buffer(2)]], constant ulong& base [[buffer(3)]],"
        "uint i [[thread_position_in_grid]]) { if(i<n) { uint b=x[i];"
        "y[i]=b>0x80000000u && b<=0xff800000u ? 0u : b; }}";
    relu_ctx ctx = {values,run};
    buffer args[] = {{values,rows,INPUT,4},{values,rows,OUTPUT,4},{NULL,0,COUNT,4}};
    osir_rt_loop(rows,threads,16384,relu_range,&ctx,args,3,relu_src,NULL,NULL,NULL,0,262144,0);
}
