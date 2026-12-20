import sympy as sp
import z3


def verify_z3() -> None:
    s = z3.Solver()

    # 1. Soft-thresholding KKT optimality: w = S(rho, lam) / d, d > 0, lam >= 0
    rho, lam, d = z3.Reals("rho lam d")
    s.push()
    s.add(d > 0, lam >= 0)
    w = z3.If(rho > lam, (rho - lam) / d, z3.If(rho < -lam, (rho + lam) / d, 0))
    # KKT: if w > 0 then d*w - rho + lam == 0; if w < 0 then d*w - rho - lam == 0;
    # if w == 0 then |rho| <= lam
    kkt = z3.And(
        z3.Implies(w > 0, d * w - rho + lam == 0),
        z3.Implies(w < 0, d * w - rho - lam == 0),
        z3.Implies(w == 0, z3.And(rho <= lam, rho >= -lam)),
    )
    s.add(z3.Not(kkt))
    assert s.check() == z3.unsat, "Lasso KKT failed"
    s.pop()
    print("Z3-1 UNSAT: Lasso soft-thresholding KKT optimality proved")

    # 2. Ridge 1D Hessian & uniqueness: for alpha > 0, x^2 + alpha > 0
    x, alpha = z3.Reals("x alpha")
    s.push()
    s.add(alpha > 0)
    s.add(x * x + alpha <= 0)
    assert s.check() == z3.unsat, "Ridge positive definiteness failed"
    s.pop()
    print("Z3-2 UNSAT: Ridge Hessian strict positive definiteness proved")

    # 3. KMeans inertia non-negativity & zero-iff-exact-match
    a1, a2, c1, c2 = z3.Reals("a1 a2 c1 c2")
    s.push()
    dist2 = (a1 - c1) ** 2 + (a2 - c2) ** 2
    s.add(z3.Or(dist2 < 0, z3.And(dist2 == 0, z3.Or(a1 != c1, a2 != c2))))
    assert s.check() == z3.unsat, "KMeans squared distance failed"
    s.pop()
    print("Z3-3 UNSAT: KMeans squared distance non-negativity & zero-iff-equal proved")

    # 4. R2 <= 1.0 whenever ss_tot > 0 and ss_res >= 0
    ss_res, ss_tot = z3.Reals("ss_res ss_tot")
    s.push()
    s.add(ss_tot > 0, ss_res >= 0)
    r2 = 1 - ss_res / ss_tot
    s.add(r2 > 1)
    assert s.check() == z3.unsat, "R2 upper bound failed"
    s.pop()
    print("Z3-4 UNSAT: R2 <= 1.0 upper bound proved")

    # 5. RBF kernel squared-distance non-negativity => kernel <= 1 and symmetric
    x1, x2, y1, y2, gamma = z3.Reals("x1 x2 y1 y2 gamma")
    s.push()
    s.add(gamma > 0)
    d2_xy = (x1 - y1) ** 2 + (x2 - y2) ** 2
    d2_yx = (y1 - x1) ** 2 + (y2 - x2) ** 2
    s.add(z3.Or(d2_xy < 0, d2_xy != d2_yx))
    assert s.check() == z3.unsat, "RBF kernel distance property failed"
    s.pop()
    print("Z3-5 UNSAT: RBF kernel distance symmetry and non-negativity proved")

    # 6. Binary hinge loss non-negativity and margin saturation
    margin = z3.Real("margin")
    s.push()
    hinge = z3.If(1 - margin > 0, 1 - margin, 0)
    s.add(z3.Or(hinge < 0, z3.And(margin >= 1, hinge != 0)))
    assert s.check() == z3.unsat, "Hinge loss bound failed"
    s.pop()
    print("Z3-6 UNSAT: Hinge loss non-negativity and zero-on-margin proved")


def verify_sympy() -> None:
    # 1. Ridge objective gradient = 0 at closed-form solution
    x, y, w, alpha = sp.symbols("x y w alpha", real=True, positive=True)
    obj = (x * w - y) ** 2 + alpha * w**2
    grad = sp.diff(obj, w)
    w_star = sp.solve(grad, w)[0]
    assert sp.simplify(w_star - (x * y) / (x**2 + alpha)) == 0
    print("SymPy-1 == 0: Ridge closed-form stationary point verified")

    # 2. Logistic sigmoid derivative & symmetry
    z = sp.Symbol("z", real=True)
    sig = 1 / (1 + sp.exp(-z))
    assert sp.simplify(sp.diff(sig, z) - sig * (1 - sig)) == 0
    assert sp.simplify((1 / (1 + sp.exp(z))) - (1 - sig)) == 0
    print("SymPy-2 == 0: Logistic sigmoid derivative & symmetry verified")

    # 3. Logistic negative log-likelihood gradient & Hessian
    yi = sp.Symbol("yi", real=True)
    nll = -yi * sp.log(sig) - (1 - yi) * sp.log(1 - sig)
    g_nll = sp.simplify(sp.diff(nll, z))
    h_nll = sp.simplify(sp.diff(g_nll, z))
    assert sp.simplify(g_nll - (sig - yi)) == 0
    assert sp.simplify(h_nll - sig * (1 - sig)) == 0
    print("SymPy-3 == 0: Logistic NLL gradient (p - y) & Hessian p(1-p) verified")

    # 4. CART regression split variance reduction identity
    n_l, n_r, s_l, s_r = sp.symbols("n_l n_r s_l s_r", positive=True)
    total_mean_sq = (s_l + s_r) ** 2 / (n_l + n_r)
    gain = s_l**2 / n_l + s_r**2 / n_r - total_mean_sq
    expected = (n_r * s_l - n_l * s_r) ** 2 / (n_l * n_r * (n_l + n_r))
    assert sp.simplify(gain - expected) == 0
    print("SymPy-4 == 0: CART SSE split gain non-negative identity verified")

    # 5. Softmax shift invariance: softmax(z - c) == softmax(z)
    z0, z1, z2, c = sp.symbols("z0 z1 z2 c", real=True)
    denom = sp.exp(z0) + sp.exp(z1) + sp.exp(z2)
    denom_c = sp.exp(z0 - c) + sp.exp(z1 - c) + sp.exp(z2 - c)
    assert sp.simplify(sp.exp(z0 - c) / denom_c - sp.exp(z0) / denom) == 0
    print("SymPy-5 == 0: Softmax log-sum-exp shift invariance verified")

    # 6. Binary Gaussian NB posterior sums to 1
    p0, p1 = sp.symbols("p0 p1", positive=True)
    post0 = p0 / (p0 + p1)
    post1 = p1 / (p0 + p1)
    assert sp.simplify(post0 + post1 - 1) == 0
    print("SymPy-6 == 0: Gaussian NB posterior normalization verified")


if __name__ == "__main__":
    verify_z3()
    verify_sympy()
    print("ALL FORMAL CHECKS PASSED")
