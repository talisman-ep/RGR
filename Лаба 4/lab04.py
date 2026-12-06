import math
from pathlib import Path
import matplotlib.pyplot as plt

A = 0.4
x0, xn, y0 = 0.0, 1.0, 2.0
h = 0.1


def f(x, y):
    if y <= 0:
        raise ValueError("Очікується додатне значення y для обчислення похідної")
    return (0.3 * A - x) / (0.3 * y)


def exact(x):
    return math.sqrt(4 + 2 * A * x - (10 / 3) * x**2)


def euler(step):
    n = round((xn - x0) / step)
    x = [x0 + i * step for i in range(n + 1)]
    y = [y0]
    slopes = []
    for i in range(n):
        slope = f(x[i], y[i])
        slopes.append(slope)
        y.append(y[i] + step * slope)
    return x, y, slopes


def runge_kutta(step):
    n = round((xn - x0) / step)
    x = [x0 + i * step for i in range(n + 1)]
    y = [y0]
    stages = []
    for i in range(n):
        k1 = step * f(x[i], y[i])
        k2 = step * f(x[i] + step / 2, y[i] + k1 / 2)
        k3 = step * f(x[i] + step / 2, y[i] + k2 / 2)
        k4 = step * f(x[i] + step, y[i] + k3)
        stages.append((k1, k2, k3, k4))
        y.append(y[i] + (k1 + 2 * k2 + 2 * k3 + k4) / 6)
    return x, y, stages


def main():
    x, ye, slopes = euler(h)
    _, yr, stages = runge_kutta(h)
    print('EULER METHOD')
    print(' i       x           y_i            f(x_i,y_i)       y_(i+1)')
    for i, slope in enumerate(slopes):
        print(f'{i:2d}   {x[i]:.1f}   {ye[i]:14.10f}   {slope:14.10f}   {ye[i+1]:14.10f}')
    print('\nRUNGE-KUTTA METHOD (ORDER 4)')
    print(' i        k1              k2              k3              k4          y_(i+1)')
    for i, k in enumerate(stages):
        print(f'{i:2d}  ' + '  '.join(f'{v:14.10f}' for v in (*k, yr[i+1])))
    print('\nCOMPARISON WITH EXACT SOLUTION')
    print(' x       exact           Euler           RK4          Euler error      RK4 error')
    for xi, ei, ri in zip(x, ye, yr):
        print(f'{xi:.1f}  {exact(xi):14.10f}  {ei:14.10f}  {ri:14.10f}  {abs(ei-exact(xi)):12.5e}  {abs(ri-exact(xi)):12.5e}')
    print('\nSTEP HALVING (ADDITIONAL CHECK)')
    for name, solve, p in [('Euler', euler, 1), ('RK4', runge_kutta, 4)]:
        _, coarse, _ = solve(h)
        _, fine, _ = solve(h / 2)
        error = max(abs(v - exact(xi)) for xi, v in zip(x, coarse))
        fine_error = max(abs(v - exact(i*h/2)) for i, v in enumerate(fine))
        estimate = abs(fine[-1] - coarse[-1]) / (2**p - 1)
        print(f'{name}: max error h={error:.10e}, h/2={fine_error:.10e}')
        print(f'  y_h(1)={coarse[-1]:.12f}, y_h/2(1)={fine[-1]:.12f}')
        print(f'  Estimated error at x=1 for h/2: {estimate:.10e}')

    dense_x = [x0 + (xn - x0)*i/500 for i in range(501)]
    plt.figure(figsize=(9, 5.5))
    plt.plot(dense_x, [exact(t) for t in dense_x], label='Exact solution', linewidth=2)
    plt.plot(x, ye, 'o--', label='Euler', markersize=4)
    plt.plot(x, yr, 's:', label='Runge-Kutta (RK4)', markersize=4)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Cauchy problem, variant 14, h = 0.1')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(__file__).with_name('lab04_graph.png'), dpi=180)
    plt.show()


if __name__ == '__main__':
    main()
