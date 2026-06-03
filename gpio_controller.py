"""
===============================================================
  gpio_controller.py  –  Control de GPIO para SBC
  Proyecto Arbeitschutz
===============================================================

INSTRUCCIONES DE USO:
  1. Copia este archivo a tu SBC (Raspberry Pi / Orange Pi, etc.)
  2. Instala: pip install RPi.GPIO
  3. En main.py cambia: "use_gpio": True
  4. Ajusta los pines según tu cableado

ESQUEMA DE PINES (Raspberry Pi BCM):
  ┌─────────────────────────────────────────┐
  │  Pin GPIO 17  →  Luz ROJA    (LOW=0V)  │
  │  Pin GPIO 27  →  Luz AMARILLA          │
  │  Pin GPIO 22  →  Luz VERDE   (HIGH=5V) │
  │  Pin GND      →  GND común             │
  └─────────────────────────────────────────┘

CONEXIÓN A LUZ LED (ejemplo):
  GPIO PIN ──→ Resistencia 330Ω ──→ LED ──→ GND

CONEXIÓN A LUZ 220V/12V (con relay):
  GPIO PIN ──→ Módulo Relay IN ──→ Relay NO ──→ Carga
"""

# ──────────────────────────────────────────────
#  OPCIÓN A: 3 PINES SEPARADOS (recomendado para concurso)
# ──────────────────────────────────────────────
"""
Cada color tiene su propio pin GPIO.
Más simple, más fácil de cablear y de entender visualmente.

Diagrama:
  GPIO 17 (BCM) ──[330Ω]──[LED ROJO]────GND
  GPIO 27 (BCM) ──[330Ω]──[LED AMARILLO]─GND
  GPIO 22 (BCM) ──[330Ω]──[LED VERDE]───GND
"""

# ──────────────────────────────────────────────
#  OPCIÓN B: PIN ÚNICO CON PWM (avanzado)
# ──────────────────────────────────────────────
"""
Un solo pin, 3 niveles de tensión promedio vía PWM.
Útil si se conecta a un solo indicador analógico.

  GPIO 18 (BCM, soporta HW PWM) ──→ Indicador

  Duty cycle:
    0%   → 0V promedio  → ROJO
    50%  → 2.5V         → AMARILLO
    100% → 5V           → VERDE

NOTA: Para LEDs de colores separados, usa Opción A.
"""

# Código de implementación para SBC
SBC_GPIO_CODE = '''
# ── Pegar esto en main.py al migrar a SBC ──

import RPi.GPIO as GPIO

class GPIOController:
    """Versión SBC con control real de pines."""

    # ─── OPCIÓN A: 3 pines ───────────────────
    def __init__(self, pin_red=17, pin_yellow=27, pin_green=22):
        self.pin_red    = pin_red
        self.pin_yellow = pin_yellow
        self.pin_green  = pin_green
        self.current_state = None

        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        GPIO.setup(pin_red,    GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(pin_yellow, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(pin_green,  GPIO.OUT, initial=GPIO.LOW)
        print(f"GPIO listo: R={pin_red} Y={pin_yellow} G={pin_green}")

    def set_state(self, state: int):
        if state == self.current_state:
            return
        self.current_state = state
        GPIO.output(self.pin_red,    GPIO.HIGH if state == 0 else GPIO.LOW)
        GPIO.output(self.pin_yellow, GPIO.HIGH if state == 1 else GPIO.LOW)
        GPIO.output(self.pin_green,  GPIO.HIGH if state == 2 else GPIO.LOW)

    def cleanup(self):
        GPIO.output(self.pin_red,    GPIO.LOW)
        GPIO.output(self.pin_yellow, GPIO.LOW)
        GPIO.output(self.pin_green,  GPIO.LOW)
        GPIO.cleanup()

    # ─── OPCIÓN B: PWM un pin ─────────────────
    # def __init__(self, pin_pwm=18, frequency=1000):
    #     self.pin = pin_pwm
    #     GPIO.setmode(GPIO.BCM)
    #     GPIO.setup(pin_pwm, GPIO.OUT)
    #     self.pwm = GPIO.PWM(pin_pwm, frequency)
    #     self.pwm.start(0)
    #
    # def set_state(self, state: int):
    #     duty = {0: 0, 1: 50, 2: 100}[state]
    #     self.pwm.ChangeDutyCycle(duty)
    #
    # def cleanup(self):
    #     self.pwm.stop()
    #     GPIO.cleanup()
'''

if __name__ == "__main__":
    print(__doc__)
    print("\n" + "="*55)
    print("  CÓDIGO PARA SBC (copiar en main.py):")
    print("="*55)
    print(SBC_GPIO_CODE)
