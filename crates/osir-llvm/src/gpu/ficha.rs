//! La ficha de cada GPU: qué sabe hacer y qué le conviene.
//!
//! El traductor y los pasos preguntan por la capacidad (`f.punto4`), nunca por la marca. Cómo se escribe algo lo sabe cada escritor.
//! Así una GPU nueva que se escribe como otra es una ficha y no un traductor.
//!
//! Los campos salen de medidas o de la documentación del fabricante; el comentario de cada uno dice cuál. Los que dependen de lo
//! que se ha medido valen para la GPU donde se midió y no se suponen en otra.
//!
//! Metal y CUDA no tienen ficha: su traductor es [`crate::metal`].

/// Cómo cuenta la GPU con enteros de 64 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Enteros64 {
    Nativos,
    /// No los hay: cada uno es un par de `u32`, la mitad baja primero.
    Pares,
}

#[derive(Debug)]
pub(crate) struct Ficha {
    /// Cómo se llama en los mensajes.
    pub nombre: &'static str,

    // --- Qué hay ---
    pub f64: bool,
    pub enteros_64: Enteros64,
    /// Hay registros y memoria de 8 y 16 bits. Si no, van en 32 y la memoria se lee por palabras.
    pub enteros_cortos: bool,
    /// Los unos y los ceros de un entero se cuentan solo en palabras de 32 bits.
    pub cuenta_en_32: bool,
    /// El resto de `f32` de la GPU es exacto, como el `fmod` de C. WGSL y SPIR-V lo definen como `a - b·trunc(a/b)`, que no lo es.
    pub resto_exacto: bool,
    /// La división y la raíz de `f32` y `f16` salen bien redondeadas. WGSL y SPIR-V dejan fallar unos ULP: en el M4, Chrome falla en
    /// una de cada cuatro raíces, y en las divisiones también si no se le pide `strictMath`.
    pub divide_exacto: bool,
    /// Hilos que caben en un grupo de trabajo.
    pub max_grupo: u32,

    // --- Qué conviene ---
    /// Un contador de 64 bits cuesta más que la cuenta del bucle: con 32 si cabe.
    pub contador_32: bool,
    /// Lee 16 bytes de una vez si cuatro vueltas seguidas son contiguas.
    pub lecturas_de_4: bool,
    /// Reduce los enteros de 32 bits de un grupo de trabajo con algo mejor que un árbol de barreras.
    pub junta_enteros: bool,
    /// Multiplica y suma de una vez cuatro bytes de cada operando, leídos por palabras.
    pub punto4: bool,
    /// Cuántas salidas de una fila y cuántas filas hace un hilo de una vez en un producto ([`super::pasos::teselas`]).
    pub teselas: Option<(u32, u32)>,
    /// `osir.batch_dot_f32` copia antes la consulta a la memoria del grupo.
    pub consulta_en_grupo: bool,
}

/// Lo que se puede suponer de cualquier GPU: ni unidades propias ni nada medido.
const COMUN: Ficha = Ficha {
    nombre: "",
    f64: false,
    enteros_64: Enteros64::Pares,
    enteros_cortos: false,
    cuenta_en_32: true,
    resto_exacto: false,
    divide_exacto: false,
    max_grupo: 1024,
    contador_32: true,
    lecturas_de_4: false,
    junta_enteros: false,
    punto4: false,
    teselas: None,
    consulta_en_grupo: false,
};

/// Medido en un M4 con Chrome, con un producto de 64×768 por 768×768: 0,82 ms uno a uno, 0,46 con 2×2, 0,25 con 1×4 y con 2×4, y 0,26 con
/// 4×4. Los hilos que no trabajan no cuestan.
const TESELAS: Option<(u32, u32)> = Some((2, 4));

/// Lo que garantiza WebGPU en cualquier navegador. Lo que alguno tiene de más va detrás de `// @osir-si`.
pub(crate) static WGSL: Ficha = Ficha { nombre: "WGSL", junta_enteros: true, punto4: true, lecturas_de_4: true, teselas: TESELAS, consulta_en_grupo: true, max_grupo: 256, ..COMUN };

/// Una AMD con ROCm. Todo lo de aquí sale de la documentación de HIP y de LLVM: está sin ejecutar en una tarjeta. El resto de reales va por
/// nuestra función, que es exacta y no depende de la biblioteca del fabricante.
pub(crate) static HIP: Ficha =
    Ficha { nombre: "HIP", f64: true, enteros_64: Enteros64::Nativos, enteros_cortos: true, cuenta_en_32: false, divide_exacto: true, ..COMUN };

/// Vulkan 1.1 con las capacidades que declare cada módulo.
pub(crate) static SPIRV: Ficha =
    Ficha { nombre: "SPIR-V", f64: true, enteros_64: Enteros64::Nativos, enteros_cortos: true, punto4: true, lecturas_de_4: true, teselas: TESELAS, ..COMUN };

/// Una con Vulkan 1.1 y nada más que lo obligatorio: sin enteros de 64, de 16 ni de 8 bits, como muchas de móvil.
pub(crate) static SPIRV_BASICO: Ficha =
    Ficha { nombre: "SPIR-V", punto4: true, lecturas_de_4: true, teselas: TESELAS, consulta_en_grupo: true, max_grupo: 256, ..COMUN };

impl Ficha {
    /// ¿Van partidos los enteros de 64 bits?
    pub(crate) fn pares(&self) -> bool {
        self.enteros_64 == Enteros64::Pares
    }
}
