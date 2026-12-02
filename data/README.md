# Datos del clasificador de texto

132 consultas sintéticas redactadas con ayuda de IA para el asistente educativo
que orienta sobre el Avance de Proyecto 1. No se obtuvieron de estudiantes reales.
El estudiante debe revisar etiquetas y respuestas antes de usarlas como evidencia.

- 72 de entrenamiento: 12 por cada una de las seis intenciones originales.
- 30 de validación: 4 por intención y 6 consultas fuera del dominio.
- 30 de prueba: 4 por intención y 6 consultas fuera del dominio.

La separación se fijó antes de ejecutar la comparación. El código rechaza duplicados
tras normalizar, quitar palabras frecuentes y aplicar stemming. Esto evita duplicados
exactos, pero no garantiza independencia semántica: las paráfrasis tienen origen y
estilo compartidos. Hace falta prueba externa con preguntas nuevas de personas.

`fallback` no es una clase entrenada: se usa para medir rechazo ante vocabulario
vacío/desconocido o puntaje de Naive Bayes inferior al umbral. Las consultas ajenas
que comparten vocabulario pueden pasar el filtro. No es un detector de dominio robusto.

Las etiquetas describen la intención principal; no certifican que una respuesta fija
contenga la información específica solicitada. Por ejemplo, una pregunta de versiones
o de privacidad requiere revisar la respuesta de la base, además de clasificarla.
