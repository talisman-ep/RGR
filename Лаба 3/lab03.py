import math
import mpmath as mp


def f(x):
    return 4 ** (math.cos(x) ** 2)


def trapezoid(a, b, n):
    h = (b - a) / n
    inner = math.fsum(f(a + i * h) for i in range(1, n))
    result = h * ((f(a) + f(b)) / 2 + inner)
    return result, inner


def simpson(a, b, n):
    if n < 2 or n % 2 != 0:
        raise ValueError('n must be positive and even')
    h = (b - a) / n
    odd = math.fsum(f(a + i * h) for i in range(1, n, 2))
    even = math.fsum(f(a + i * h) for i in range(2, n, 2))
    result = h / 3 * (f(a) + 4 * odd + 2 * even + f(b))
    return result, odd, even


def reference_value():
    # Exact series representation, evaluated with extra precision.
    mp.mp.dps = 60
    z = mp.log(2) ** 2 / 4
    term = mp.mpf(1)
    total = term
    for j in range(1, 13):
        term *= z / j ** 2
        total += term
    # Bound for the omitted terms j >= 13.
    tail = 3 * mp.pi * (term * z / 13 ** 2) / (1 - z / 14 ** 2)
    return 3 * mp.pi * total, tail


a = 0.0
b = 3 * math.pi / 2
eps = 1e-5
k = math.log(4)
M2_bound = 4 * (k ** 2 + 2 * k)
reference, tail = reference_value()

print('TRAPEZOID METHOD')
h_max = math.sqrt(12 * eps / (M2_bound * (b - a)))
n_min = (b - a) / h_max
n = math.ceil(n_min)
h = (b - a) / n
T, inner = trapezoid(a, b, n)
error_bound = M2_bound * (b - a) * h ** 2 / 12
previous_bound = M2_bound * (b - a) ** 3 / (12 * (n - 1) ** 2)
print(f'Interval: [{a:.0f}, {b:.12f}]')
print(f'eps = {eps:.1e}; M2 upper bound = {M2_bound:.12f}')
print(f'h_max = {h_max:.12f}; n_min = {n_min:.12f}')
print(f'n = {n}; h = {h:.12f}')
print('i       x_i              f(x_i)')
for i in (0, 1, 2, n - 1, n):
    x = a + i * h
    print(f'{i:<7d} {x:16.12f} {f(x):16.12f}')
print(f'Interior sum = {inner:.12f}')
print(f'T = {T:.15f}')
print(f'Bound for n-1 = {previous_bound:.12e}')
print(f'Bound for n   = {error_bound:.12e}')
print(f'Accuracy guaranteed by bound: {error_bound <= eps}')

print('\nSIMPSON METHOD AND RUNGE RULE')
n_s = 2
S, odd, even = simpson(a, b, n_s)
print('n       h               odd sum          even sum         S                 Runge error')
print(f'{n_s:<7d} {(b-a)/n_s:.12f}  {odd:16.12f} {even:16.12f}  {S:.12f}  -')
for iteration in range(1, 31):
    n_s *= 2
    S_new, odd, even = simpson(a, b, n_s)
    runge = abs(S_new - S) / (2 ** 4 - 1)
    print(f'{n_s:<7d} {(b-a)/n_s:.12f}  {odd:16.12f} {even:16.12f}  {S_new:.12f}  {runge:.12e}')
    S = S_new
    if runge <= eps:
        break
else:
    raise RuntimeError('Runge criterion not reached')
print(f'Final n = {n_s}; doublings = {iteration}')
print(f'S = {S:.15f}; Runge estimate = {runge:.12e}')
print(f'Runge criterion reached: {runge <= eps}')

print('\nINDEPENDENT REFERENCE AND ERRORS')
print('Reference (series) =', mp.nstr(reference, 45))
print('Series tail bound =', mp.nstr(tail, 8))
# Convert the actually returned float values, not their rounded display strings.
err_T = abs(mp.mpf(T) - reference)
err_S = abs(mp.mpf(S) - reference)
print('Absolute difference for T =', mp.nstr(err_T, 10))
print('Absolute difference for S =', mp.nstr(err_S, 10))
print('Reference check for both:', max(err_T, err_S) + tail <= eps)
print(f'Answer (trapezoid): {T:.5f}')
print(f'Answer (Simpson):   {S:.5f}')
