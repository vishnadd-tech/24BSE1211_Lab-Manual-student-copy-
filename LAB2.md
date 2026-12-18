## Experiment 2: Introducing Different Libraries of Python (`NumPy`, `SymPy`, `Matplotlib`)

### Aim
Introduce the scientific Python libraries `NumPy`, `SymPy`, and `Matplotlib` as effective computational tools for array manipulation, symbolic algebra/calculus, and mathematical visualization.

### Theory & Computational Context
* **Analytical Formulation:** Engineering mathematics requires two complementary modes of computation:

  1. **Symbolic Computer Algebra (`SymPy`):** Exact manipulation of algebraic expressions, analytical differentiation $\frac{df}{dx}$, indefinite/definite integration $\int f(x)\,dx$, limits $\lim_{x \to x_0} f(x)$, and Taylor series expansions $\sum_{n=0}^N \frac{f^{(n)}(0)}{n!}x^n$.
  2. **Vectorized Tensor & Array Computing (`NumPy`):** Discretizing continuous domains $[a, b]$ into $N$-point vectors $\mathbf{x} \in \mathbb{R}^N$ and 2D matrices $\mathbf{A} \in \mathbb{R}^{M \times N}$ to perform simultaneous element-wise operations without slow scalar loops.
* **Computational Bridge:** `SymPy` derives the exact closed-form mathematical formula, `sp.lambdify()` compiles that symbolic expression into a fast `NumPy` vector function, and `Matplotlib` renders the resulting curves, bar charts, and statistical histograms.

### Algorithm
* **Step 1:** Import `numpy as np`, `sympy as sp`, and `matplotlib.pyplot as plt`.
* **Step 2:** Create 1D and 2D `NumPy` arrays from lists and built-in functions (`zeros`, `ones`, `arange`, `linspace`), and perform element-wise arithmetic, trigonometric/exponential evaluations, reshaping, slicing, aggregations (`sum`, `mean`, `max`, `min`), and broadcasting.
* **Step 3:** Define symbolic variables in `SymPy` using `sp.symbols()`, and perform algebraic simplification (`sp.simplify`), expansion (`sp.expand`), and equation solving (`sp.Eq`, `sp.solve`).
* **Step 4:** Perform symbolic calculus operations in `SymPy`: differentiation (`sp.diff`), integration (`sp.integrate`), limits (`sp.limit`), and Taylor/Maclaurin series expansion (`sp.series`).
* **Step 5:** Generate and customize scientific plots in `Matplotlib`, including line plots, scatter plots, bar plots, histograms, and customized styled curves.

### Case
1. **NumPy:** Create 1D array `[1, 2, 3, 4, 5]` and 2D array `[[1, 2, 3], [4, 5, 6]]`; evaluate element-wise operations on `a = [1, 2, 3]` and `b = [4, 5, 6]`; compute $\sin([0, \pi/2, \pi])$, $e^a$, and $\sqrt{a}$; reshape `np.arange(6)` to `(2,3)`; slice and aggregate arrays; and broadcast a 1D array across a 2D array.
2. **SymPy:** Simplify and expand $x^2 + 2x + 1 = (x+1)^2$; solve $x^2 - 4 = 0$; differentiate and integrate $f(x) = \sin(x)e^x$; evaluate $\lim_{x \to 0} \frac{\sin x}{x}$; and compute the Maclaurin series of $e^x$ up to $O(x^6)$.
3. **Matplotlib:** Plot line and scatter data $x = [1, 2, 3, 4, 5], y = [2, 3, 5, 7, 11]$, categorical bar charts, and normal distribution histograms.

```{pyodide-python}








### Result and Discussion
Practiced vectorized array creation, slicing, and broadcasting in `NumPy`, exact symbolic differentiation, integration, limits, and series expansions in `SymPy`, and scientific plotting in `Matplotlib`.

---

(https://colab.research.google.com/drive/1I243uUhy4py9ZCgFG0gmt6U3gztX05Yq?usp=sharing)
