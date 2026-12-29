//! De donde salen los kernels de WebGPU, Vulkan y AMD: una representación que no es de ninguna, y lo que cada una sabe hacer, aparte.
//!
//! ```text
//! RVSDG ── baja ──► Nucleo ── pasos (según la ficha) ──► Nucleo ── un escritor por lenguaje ──► WGSL, SPIR-V, HIP
//! ```
//!
//! - [`ficha`]: qué sabe hacer cada GPU y qué le conviene. Nadie pregunta por la marca.
//! - [`nucleo`]: el kernel, como valores con tipo que se definen una vez, y quien los construye y simplifica.
//! - [`baja`]: del programa al núcleo. Aquí se decide lo que significa: trampas, redondeos, límites.
//! - [`pasos`]: del núcleo al núcleo: comprobaciones fuera de los bucles, contadores de 32 bits, y lo que la GPU no tiene (enteros
//!   de 64, de 16 y de 8 bits) escrito con lo que tiene.
//! - [`ayudas`]: las cuentas largas que salen como función: dividir en 64 bits, el `fmod` exacto, la división bien redondeada.
//! - [`texto`]: lo que comparten los lenguajes que son texto. [`hip`] es el de AMD.
//!
//! Metal y CUDA no pasan por aquí: tienen su propio traductor ([`crate::metal`]), con las teselas y los afinados que piden.

pub(crate) mod ayudas;
pub(crate) mod baja;
pub(crate) mod ficha;
pub(crate) mod hip;
pub(crate) mod nucleo;
pub(crate) mod pasos;
pub(crate) mod texto;
