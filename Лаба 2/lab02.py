import math
import matplotlib.pyplot as plt


def f(x):
    return math.cos(5 * x) ** 3


def df(x):
    return -15 * math.cos(5 * x) ** 2 * math.sin(5 * x)


def sweep(lower, diag, upper, rhs):
    # Прямий та зворотний хід методу прогонки (3.31)-(3.34).
    size = len(rhs)
    p = [0.0] * size
    q = [0.0] * size
    denom = [0.0] * size
    p[0] = -upper[0] / diag[0]
    q[0] = rhs[0] / diag[0]
    denom[0] = diag[0]
    for i in range(1, size):
        denom[i] = diag[i] + lower[i] * p[i - 1]
        p[i] = -upper[i] / denom[i]
        q[i] = (rhs[i] - lower[i] * q[i - 1]) / denom[i]
    n = [0.0] * size
    n[-1] = q[-1]
    for i in range(size - 2, -1, -1):
        n[i] = p[i] * n[i + 1] + q[i]
    return n, p, q, denom


def build_spline(x, y, h, left_slope, right_slope):
    # Система (6.28), (6.29) для сталого кроку.
    size = len(x)
    lower = [0.0] + [1.0] * (size - 2) + [0.0]
    diag = [1.0] + [4.0] * (size - 2) + [1.0]
    upper = [0.0] + [1.0] * (size - 2) + [0.0]
    rhs = [left_slope] + [3 * (y[i + 1] - y[i - 1]) / h
                          for i in range(1, size - 1)] + [right_slope]
    n, p, q, denom = sweep(lower, diag, upper, rhs)
    coefficients = []
    for i in range(size - 1):
        slope = (y[i + 1] - y[i]) / h
        a = y[i]
        b = n[i]
        c = (3 * slope - 2 * n[i] - n[i + 1]) / h
        d = (n[i] + n[i + 1] - 2 * slope) / h ** 2
        coefficients.append((a, b, c, d))
    return n, coefficients, rhs, p, q, denom


def spline_value(z, x, y, n, h):
    # Безпосереднє обчислення за формулою (6.25).
    if not x[0] <= z <= x[-1]:
        raise ValueError('Point is outside the interpolation interval')
    i = 0
    while i < len(x) - 2 and z > x[i + 1]:
        i += 1
    t = (z - x[i]) / h
    return (y[i] * (1 - t) ** 2 * (1 + 2 * t)
            + y[i + 1] * t ** 2 * (3 - 2 * t)
            + n[i] * h * t * (1 - t) ** 2
            - n[i + 1] * h * t ** 2 * (1 - t))


def local_value(coef, u):
    a, b, c, d = coef
    return a + b * u + c * u ** 2 + d * u ** 3


def local_first(coef, u):
    _, b, c, d = coef
    return b + 2 * c * u + 3 * d * u ** 2


def local_second(coef, u):
    _, _, c, d = coef
    return 2 * c + 6 * d * u


def main():
    a, b = 0.0, 0.5
    N = 10
    h = (b - a) / N
    x = [a + i * h for i in range(N + 1)]
    y = [f(z) for z in x]
    n, coef, rhs, p, q, denom = build_spline(x, y, h, df(a), df(b))
    print('Variant 14: f(x) = cos(5x)^3')
    print(f'N = {N}, nodes = {len(x)}, h = {h:.2f}')
    print(f"Boundary slopes: {df(a):.12f}, {df(b):.12f}")
    print('\nNodes and sweep results:')
    print(' i    x_i         y_i          RHS          P_i          Q_i          n_i')
    for i in range(N + 1):
        print(f'{i:2d}  {x[i]:.2f}  {y[i]:12.8f} {rhs[i]:12.8f} '
              f'{p[i]:12.8f} {q[i]:12.8f} {n[i]:12.8f}')
    print('\nLocal coefficients (u = x - x_i):')
    print(' i       a_i           b_i           c_i           d_i')
    for i, row in enumerate(coef):
        print(f'{i:2d} ' + ' '.join(f'{v:13.8f}' for v in row))

    # Перевірка умов інтерполяції та неперервності похідних.
    node_error = max(max(abs(local_value(coef[i], 0) - y[i]),
                         abs(local_value(coef[i], h) - y[i + 1]))
                     for i in range(N))
    jump1 = max(abs(local_first(coef[i], h) - local_first(coef[i + 1], 0))
                for i in range(N - 1))
    jump2 = max(abs(local_second(coef[i], h) - local_second(coef[i + 1], 0))
                for i in range(N - 1))
    boundary_error = max(abs(local_first(coef[0], 0) - df(a)),
                         abs(local_first(coef[-1], h) - df(b)))
    residual = max(abs(n[i - 1] + 4 * n[i] + n[i + 1] - rhs[i])
                   for i in range(1, N))
    print('\nChecks:')
    print(f'Max node error:     {node_error:.3e}')
    print(f'Max first jump:     {jump1:.3e}')
    print(f'Max second jump:    {jump2:.3e}')
    print(f'Max boundary error: {boundary_error:.3e}')
    print(f'Max system residual:{residual:.3e}')
    assert max(node_error, jump1, jump2, boundary_error, residual) < 1e-10

    print('\nErrors at interval midpoints:')
    print('    x          f(x)           S(x)           abs error')
    for i in range(N):
        z = (x[i] + x[i + 1]) / 2
        s = spline_value(z, x, y, n, h)
        print(f'{z:.3f}   {f(z):13.9f}  {s:13.9f}  {abs(f(z)-s):.6e}')
    grid = [a + (b - a) * i / 10000 for i in range(10001)]
    f_values = [f(z) for z in grid]
    s_values = [spline_value(z, x, y, n, h) for z in grid]
    errors = [abs(v - w) for v, w in zip(f_values, s_values)]
    index = errors.index(max(errors))
    M4 = (3 * 5 ** 4 + 15 ** 4) / 4
    theoretical_bound = 29 * M4 * h ** 4 / 384
    print(f'Grid max error: {errors[index]:.9e} at x = {grid[index]:.5f}')
    print(f'Theoretical upper bound: {theoretical_bound:.9e}')
    assert errors[index] <= theoretical_bound

    plt.figure(figsize=(9, 5))
    plt.plot(grid, f_values, label='f(x) = cos³(5x)', linewidth=2)
    plt.plot(grid, s_values, '--', label='Кубічний сплайн S(x)', linewidth=1.6)
    plt.scatter(x, y, color='black', s=25, label='Вузли сплайна', zorder=3)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Кубічний сплайн, варіант 14')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('lab02_graph.png', dpi=200)
    plt.show()


if __name__ == '__main__':
    main()
