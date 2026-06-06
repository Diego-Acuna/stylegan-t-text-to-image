# Text-to-Image Synthesis using StyleGAN-T Architecture

Implementación algorítmica y evaluación de la arquitectura StyleGAN-T para la síntesis texto-a-imagen de alta velocidad, explorando la viabilidad de las Redes Generativas Adversariales (GANs) frente a los modelos de difusión contemporáneos. Estructuración del proceso de generación *zero-shot* mediante la integración de codificadores textuales robustos (arquitectura dual CLIP-T5) para dirigir el espacio latente del generador.

Adaptación de la arquitectura base en PyTorch y ejecución de un proceso de *fine-tuning* sobre el conjunto de datos Oxford Flowers 102. Evaluación cuantitativa y cualitativa del rendimiento generativo analizando métricas de distancia de Inception de Frechet (FID) para la calidad perceptual y el *CLIP score* para la fidelidad semántica texto-imagen. Exploración empírica del espacio latente mediante interpolaciones, *ablation studies* y manipulación de parámetros de truncamiento, documentando las limitantes de resolución y la dependencia de la calidad del *conditioning* textual en la estabilidad del entrenamiento.

**Entorno y Dependencias**

Configuración del entorno de ejecución computacional en las siguientes librerías principales:
* `torch` y `torchvision`: Framework base para la construcción y entrenamiento de la arquitectura.
* `transformers`: Integración de la librería de Hugging Face para el despliegue del modelo de lenguaje T5.
* `clip`: Utilización de la arquitectura de OpenAI para la extracción de características y cálculo del alineamiento semántico texto-imagen.

**Referencias**

* Sauer, A., Karras, T., Laine, S., Geiger, A., & Aila, T. (2023). [StyleGAN-T: Unlocking the Power of GANs for Fast Large-Scale Text-to-Image Synthesis](https://arxiv.org/abs/2301.09515). *arXiv preprint arXiv:2301.09515*.