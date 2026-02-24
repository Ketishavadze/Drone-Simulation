from dataclasses import dataclass

@dataclass(frozen=True)
class Stage:
    W: int
    H: int

@dataclass(frozen=True)
class RK4Params:
    T: float = 9.0
    dt: float = 0.06
    kp: float = 3.2
    kd: float = 5.2
    m: float = 1.0
    Rsafe: float = 28.0
    krep: float = 900.0
    vmax: float = 220.0
    repel_every: int = 2
