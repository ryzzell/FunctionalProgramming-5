from dataclasses import dataclass
import math

# ==========================================
# Частина 1. Комплексні числа (Complex)
# Опис: ADT для комплексних чисел та базова арифметика.
# [cite: 133-138]
# ==========================================

@dataclass(frozen=True)
class Complex:
    re: float # реальна частина
    im: float # уявна частина

    def __repr__(self):
        sign = "+" if self.im >= 0 else "-"
        return f"({self.re} {sign} {abs(self.im)}i)"

# Додавання
def complex_add(c1: Complex, c2: Complex) -> Complex:
    match (c1, c2):
        case (Complex(r1, i1), Complex(r2, i2)):
            return Complex(r1 + r2, i1 + i2)

# Віднімання
def complex_sub(c1: Complex, c2: Complex) -> Complex:
    match (c1, c2):
        case (Complex(r1, i1), Complex(r2, i2)):
            return Complex(r1 - r2, i1 - i2)

# Множення: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
def complex_mul(c1: Complex, c2: Complex) -> Complex:
    match (c1, c2):
        case (Complex(r1, i1), Complex(r2, i2)):
            real_part = r1 * r2 - i1 * i2
            imag_part = r1 * i2 + i1 * r2
            return Complex(real_part, imag_part)

# Спряжене число: a - bi
def complex_conjugate(c: Complex) -> Complex:
    match c:
        case Complex(r, i):
            return Complex(r, -i)

# Модуль числа: sqrt(a^2 + b^2)
def complex_modulus(c: Complex) -> float:
    match c:
        case Complex(r, i):
            return math.sqrt(r**2 + i**2)


# ==========================================
# Частина 2. Вектори 3D (Vector3)
# Опис: ADT для векторів та операції норми, скалярного, векторного і мішаного добутків.
# [cite: 142-143]
# ==========================================

@dataclass(frozen=True)
class Vector3:
    x: float
    y: float
    z: float

# Норма (довжина) вектора
def vec_norm(v: Vector3) -> float:
    match v:
        case Vector3(x, y, z):
            return math.sqrt(x**2 + y**2 + z**2)

# Скалярний добуток (Dot product)
def vec_dot(v1: Vector3, v2: Vector3) -> float:
    match (v1, v2):
        case (Vector3(x1, y1, z1), Vector3(x2, y2, z2)):
            return x1 * x2 + y1 * y2 + z1 * z2

# Векторний добуток (Cross product)
def vec_cross(v1: Vector3, v2: Vector3) -> Vector3:
    match (v1, v2):
        case (Vector3(x1, y1, z1), Vector3(x2, y2, z2)):
            return Vector3(
                y1 * z2 - z1 * y2,
                z1 * x2 - x1 * z2,
                x1 * y2 - y1 * x2
            )

# Мішаний добуток (Scalar triple product): a . (b x c)
def vec_triple(v1: Vector3, v2: Vector3, v3: Vector3) -> float:
    # Використовуємо попередні функції (незмінність зберігається)
    return vec_dot(v1, vec_cross(v2, v3))


# ==========================================
# Частина 3. Матриця 2x2 та лінійні перетворення
# Опис: Детермінант, обернена матриця, добуток матриць.
# [cite: 147-148]
# ==========================================

@dataclass(frozen=True)
class Matrix2:
    a: float; b: float
    c: float; d: float
    # Представлення: | a  b |
    #                | c  d |

    def __repr__(self):
        return f"|{self.a} {self.b}|\n|{self.c} {self.d}|"

# Детермінант: ad - bc
def mat_det(m: Matrix2) -> float:
    match m:
        case Matrix2(a, b, c, d):
            return a * d - b * c

# Добуток матриць
def mat_mul(m1: Matrix2, m2: Matrix2) -> Matrix2:
    match (m1, m2):
        case (Matrix2(a1, b1, c1, d1), Matrix2(a2, b2, c2, d2)):
            # Рядок на стовпчик
            return Matrix2(
                a1 * a2 + b1 * c2,  a1 * b2 + b1 * d2,
                c1 * a2 + d1 * c2,  c1 * b2 + d1 * d2
            )

# Обернена матриця (Inverse)
def mat_inverse(m: Matrix2) -> Matrix2 | None:
    det = mat_det(m)
    match m:
        case Matrix2(a, b, c, d) if det != 0:
            inv_det = 1 / det
            # Формула: (1/det) * | d  -b |
            #                    | -c  a |
            return Matrix2(
                d * inv_det, -b * inv_det,
                -c * inv_det, a * inv_det
            )
        case _:
            return None # Детермінант = 0, оберненої не існує


# ==========================================
# Головна функція (Main) для перевірки
# ==========================================
if __name__ == "__main__":
    print("--- 1. Complex Numbers ---")
    c1 = Complex(3, 4)
    c2 = Complex(1, 2)
    
    print(f"c1: {c1}, c2: {c2}")
    print(f"Sum: {complex_add(c1, c2)}")        # (4 + 6i)
    print(f"Sub: {complex_sub(c1, c2)}")        # (2 + 2i)
    print(f"Mul: {complex_mul(c1, c2)}")        # (3-8) + (6+4)i = -5 + 10i
    print(f"Conjugate c1: {complex_conjugate(c1)}") # (3 - 4i)
    print(f"Modulus c1: {complex_modulus(c1)}")     # 5.0

    print("\n--- 2. 3D Vectors ---")
    v1 = Vector3(1, 0, 0)
    v2 = Vector3(0, 1, 0)
    v3 = Vector3(0, 0, 1)
    
    print(f"v1: {v1}, v2: {v2}")
    print(f"Norm v1: {vec_norm(v1)}")           # 1.0
    print(f"Dot v1.v2: {vec_dot(v1, v2)}")      # 0.0 (orthogonal)
    print(f"Cross v1xv2: {vec_cross(v1, v2)}")  # (0, 0, 1) -> v3
    print(f"Triple product (v1, v2, v3): {vec_triple(v1, v2, v3)}") # 1.0

    print("\n--- 3. Matrices 2x2 ---")
    m1 = Matrix2(1, 2, 3, 4)
    m2 = Matrix2(2, 0, 1, 2)
    
    print(f"M1:\n{m1}")
    print(f"Determinant M1: {mat_det(m1)}")     # 1*4 - 2*3 = -2
    print(f"M1 * M2:\n{mat_mul(m1, m2)}")
    
    print(f"Inverse M1:\n{mat_inverse(m1)}")
    
    singular = Matrix2(1, 2, 2, 4) # det = 0
    print(f"Inverse of singular matrix: {mat_inverse(singular)}") # None