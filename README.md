# TFG

Este repositorio contiene toda la información relacionadda con el Trabajo de Fin de Grado de Mario Fernández Blanco, para el Grado en Ciencia de Datos e Inteligencia Artificial.

## Calibración de modelos basados en agentes diferenciables para la inferencia de parámetros de movilidad a partir de datos agregados

Los modelos basados en agentes (ABMs) permiten estudiar cómo determinadas reglas de comportamiento a escala individual producen patrones observables a escala global. Habitualmente, este proceso se realiza en sentido directo: se definen las reglas de los agentes y se analiza el comportamiento emergente de la simulación.

Los ABMs diferenciables permiten explorar también el problema inverso: dado un conjunto de observaciones agregadas, estudiar qué parámetros de comportamiento de los agentes son compatibles con los patrones observados. Al poder calcular gradientes a través de la simulación, estos parámetros pueden calibrarse mediante técnicas de optimización basadas en gradiente.

El trabajo consistirá en desarrollar un ABM diferenciable aplicado a movilidad urbana. En una primera fase se utilizará un entorno sintético, en el que los parámetros reales sean conocidos, para estudiar la capacidad del método para recuperarlos y analizar posibles problemas de identificabilidad. Posteriormente, el modelo se aplicará a un escenario acotado basado en datos abiertos de movilidad de Madrid, con el objetivo de calibrar parámetros de comportamiento que permitan reproducir patrones observados en los datos reales.

El trabajo analizará tanto la capacidad de ajuste del modelo como las limitaciones de inferir parámetros microscópicos a partir de información agregada.