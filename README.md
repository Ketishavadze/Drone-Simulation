# Drone Show Simulation

## 2D Swarm Control, Shape Formation & Dynamic Tracking

**Author:** Ketevan Shavadze

---

## Project Overview

This project simulates a 2D illuminated drone swarm capable of forming shapes and dynamically tracking a moving object — just like a real drone light show, but fully in simulation.

The swarm performs three major tasks:

* **Task 1:** Form a handwritten signature — `"SHAVADZE"` — using skeleton centerline extraction.
* **Task 2:** Form a greeting message — `"Happy New Year!"` — from rendered text.
* **Task 3:** Dynamically track a moving object while preserving the greeting shape.

The pipeline integrates:

* Image preprocessing
* Skeletonization
* Target point sampling
* Optimal assignment (Hungarian Algorithm)
* Continuous-time second-order dynamics
* RK4 numerical integration
* Collision avoidance

---

# System Pipeline

## High-Level Flow

1. **Target Extraction**

   * Convert image or text into binary ink mask
   * Skeletonize the mask to obtain centerlines

2. **Target Sampling**

   * Select exactly `N` well-distributed points

3. **Optimal Assignment**

   * Assign drones to targets using Hungarian Algorithm

4. **Motion Simulation**

   * Integrate second-order dynamics with damping & repulsion

5. **Visualization**

   * Save final formations, path plots, and GIF animations

---

## Coordinate Conventions

* Images use **top-left origin**
* Simulation uses **bottom-left origin**

Coordinate conversion:


```

ysim = H - yimg

```

---

# Task 1: Handwritten Name Formation

## Ink Mask from Photo

The handwritten grayscale image is processed using:

* Gaussian blur (noise reduction)
* Otsu thresholding (binary inversion)
* Morphological closing (gap filling)
* Border artifact removal (flood-fill cleanup)

---

## Skeleton Centerline Extraction

Skeletonization is performed via thinning:

```python
S = skeletonize(ink > 0)

```

Skeleton pixels become target candidates.

---

## Target Sampling

To select exactly `N` well-spaced targets:

* **Farthest Point Sampling (FPS)**
* **Minimum spacing constraint**
* **Snap-to-skeleton adjustment**

This ensures uniform distribution along the centerline.

---

## Initial Drone Layout

Drones begin as a horizontal line below the formation:

$$x_i(0) = \left( x_{\min} + \frac{i}{N-1}(x_{\max} - x_{\min}), \; y_c - 0.3H \right), \quad i = 0, \dots, N-1$$

# Task 2: Greeting Text Formation

## Text Rendering

* Rendered on white canvas using scalable TTF font
* Auto-fit font sizing
* Optional stroke for thicker skeletons

---

## Skeleton Extraction

Same preprocessing pipeline as Task 1.

A connected-component filter ensures only meaningful letter skeletons remain.

---

## Transition from Task 1 → Task 2

Task 2 starts from final Task 1 positions, scaled to new stage size:

$$x^{(2)}_{i,0} = \left( x^{(1)}_i \frac{W_2}{W_1}, y^{(1)}_i \frac{H_2}{H_1} \right)$$

---

# Optimal Assignment (Hungarian Algorithm)

Given:

* Initial positions $x_i$
* Target positions $t_j$

Cost matrix:

$$C_{ij} = |x_i - t_j|^2$$

Minimize:

$$\min_{\pi \in S_N} \sum_{i=1}^{N} C_{i,\pi(i)}$$

This produces minimum total travel distance.

---

# 🛰 Drone Dynamics & RK4 Simulation

## Second-Order Model

Each drone has:

$$\dot{x}_i = v_i$$

$$\dot{v}_i = \frac{1}{m} \left( k_p(x_{T,i} - x_i) - k_d v_i - F_i^{rep} \right)$$

Where:

* `kp` → attraction gain
* `kd` → damping
* `Frep` → repulsion force

---

## Collision Avoidance

For drones closer than `Rsafe`:

$$F_i^{rep} += k_{rep} \frac{x_i - x_j}{|x_i - x_j|^3}$$

KD-tree is used for efficient neighbor search.

---

## RK4 Numerical Integration

Fixed-step 4th-order Runge–Kutta method.

Additional constraints:

* Velocity clamp: $|v_i| \leq v_{max}$
* Optional rectangular flight arena bounds

---

# Task 3: Dynamic Tracking & Shape Preservation

## Goal

Start from greeting formation and:

* Track a moving object
* Preserve greeting geometry

---

## Synthetic Video Generation

A black circle moves smoothly on white background.

Its centroid is known:

$$c(t) = (c_x(t), c_y(t))$$

---

## 📐 Shape Preservation Model

Let:

* $p_i$ = template formation (Task 2 result)
* $\bar{p}$ = centroid

Relative offsets:

$$r_i = p_i - \bar{p}$$

Time-varying targets:

$$T_i(k) = \tilde{c}(k) + r_i$$

This guarantees:

$$T_i(k) - T_j(k) = r_i - r_j$$

Formation shape remains unchanged.

---

## Time-Varying RK4

Same simulator, but target becomes time-dependent:

$$\dot{v}_i = \frac{1}{m} \left( k_p(T_i(t) - x_i) - k_d v_i - F_i^{rep} \right)$$

---

# Outputs

### Task 1

* `task1_final.png`
* `task1_paths.png`
* `task1.gif`
* `task1_targets_debug.png`
* `task1_final_positions.npy`

### Task 2

* `task2_final.png`
* `task2_paths.png`
* `task2.gif`
* `task2_targets_debug.png`
* `task2_final_positions.npy`

### Task 3

* `task3_synth.mp4`
* `task3_paths.png`
* `task3.gif`
* `task3_trajectories.npy`

`.npy` files allow reproducible visualization.

---

# Key Parameters

| Parameter | Meaning | Typical Value |
| --- | --- | --- |
| N | Number of drones | 150–250 |
| kp | Attraction gain | 3.0–3.2 |
| kd | Damping gain | 5.2–5.4 |
| Rsafe | Collision radius (px) | 28 |
| krep | Repulsion strength | 900 |
| vmax | Max speed (px/s) | 220 |
| dt | Simulation step (s) | 0.06 |

---

# How to Run

## Tasks 1 & 2

```bash
python drone_simulator.py \
  --handwritten_path "Shavadze_handwritten.png" \
  --num_drones 220

```

---

## Task 3

```bash
python task3_swarm.py

```

---

# Conclusion

This project demonstrates a full swarm-control pipeline:

* Centerline extraction from images and text
* Optimal assignment with minimum travel cost
* Smooth motion with damping and collision avoidance
* Dynamic tracking while preserving formation geometry

It combines computer vision, optimization, and dynamical systems into a cohesive drone show simulation framework.