import math
from pathlib import Path
import matplotlib.pyplot as plt


def f(x):
    g = 3 * x**6 - 7 * x
    return math.copysign(abs(g)**(1 / 3), g)


def lagrange(x, xs, ys):
    result = 0.0
    for i in range(len(xs)):
        p = 1.0
        for j in range(len(xs)):
            if j != i:
                p *= (x - xs[j]) / (xs[i] - xs[j])
        result += ys[i] * p
    return result


def differences(ys):
    table = [ys[:]]
    for k in range(1, len(ys)):
        prev = table[k - 1]
        table.append([prev[i + 1] - prev[i] for i in range(len(prev) - 1)])
    return table


def newton(x, x0, h, table):
    q = (x - x0) / h
    result = table[0][0]
    term = 1.0
    for k in range(1, len(table)):
        term *= (q - k + 1) / k
        result += table[k][0] * term
    return result


def error_bound(x, xs):
    # На [-2.6, -2] маємо |f^(6)(x)| <= 97 (обґрунтовано у звіті).
    assert -2.6 - 1e-12 <= x <= -2.0 + 1e-12
    omega = math.prod(x - xi for xi in xs)
    return 97 * abs(omega) / math.factorial(6)


def main():
    a, b, n = -2.5, -2.0, 5
    eps = 1e-3
    h = (b - a) / n
    xs = [a + i * h for i in range(n + 1)]
    ys = [f(x) for x in xs]
    table = differences(ys)

    print('Variant 14: interpolation (6 nodes)')
    print(f'a = {a}, b = {b}, h = {h}, eps = {eps}')
    print('\nFinite differences:')
    print(f'{"x":>6}' + ''.join(f'{s:>16}' for s in ['y', 'D1', 'D2', 'D3', 'D4', 'D5']))
    for i, x in enumerate(xs):
        print(f'{x:6.1f}' + ''.join(f'{table[k][i]:16.12f}' for k in range(n + 1 - i)))

    print('\nNewton coefficients D^k y0:')
    for k in range(n + 1):
        print(f'k={k}: {table[k][0]:.15f}')

    print('\nCheck at nodes:')
    for i, x in enumerate(xs):
        l = lagrange(x, xs, ys)
        p = newton(x, a, h, table)
        print(f'x={x:5.1f}  f={ys[i]:.12f}  L={l:.12f}  N={p:.12f}')
        assert abs(l - ys[i]) < 1e-11 and abs(p - ys[i]) < 1e-11

    for x in [-2.25, -2.6]:
        exact = f(x)
        l = lagrange(x, xs, ys)
        p = newton(x, a, h, table)
        bound = error_bound(x, xs)
        print(f'\nx = {x}:')
        print(f'f(x) = {exact:.12f}')
        print(f'L(x) = {l:.12f}')
        print(f'N(x) = {p:.12f}')
        print(f'|f-L| = {abs(exact-l):.9e}')
        print(f'|f-N| = {abs(exact-p):.9e}')
        print(f'|L-N| = {abs(l-p):.3e}')
        print(f'Error bound = {bound:.9e}')
        print(f'Accuracy achieved: {max(abs(exact-l), abs(exact-p)) <= eps and bound <= eps}')
        assert abs(l-p) < 1e-10
        assert max(abs(exact-l), abs(exact-p)) <= bound + 1e-12 < eps

    grid = [-2.6 + i * 0.6 / 600 for i in range(601)]
    plt.figure(figsize=(9, 5.5))
    plt.plot(grid, [f(x) for x in grid], label='f(x)', linewidth=3)
    plt.plot(grid, [lagrange(x, xs, ys) for x in grid], '--', label='L5(x)', linewidth=2)
    plt.plot(grid, [newton(x, a, h, table) for x in grid], ':', label='N5(x)', linewidth=1.8)
    plt.scatter(xs, ys, marker='o', facecolors='none', edgecolors='black', label='Вузли інтерполяції', zorder=5)
    plt.axvline(-2.25, linestyle=':', color='gray', alpha=0.6)
    plt.axvline(-2.6, linestyle=':', color='gray', alpha=0.6)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Інтерполяція функції, варіант 14')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    output = Path(__file__).with_name('lab01_graph.png')
    plt.savefig(output, dpi=200)
    print(f'\nGraph saved: {output.name}')
    plt.show()


if __name__ == '__main__':
    main()
