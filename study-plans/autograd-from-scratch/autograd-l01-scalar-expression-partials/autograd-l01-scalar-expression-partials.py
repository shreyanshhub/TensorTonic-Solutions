def scalar_expression_partials(a: float, b: float, c: float, h: float) -> tuple[float, float, float, float]:
    """
    Returns the expression value and numerical partials for a, b, and c.
    """
    def d(a,b,c):
        return a*b+c 
    def g_a(h):
        return (d(a+h,b,c) - d(a,b,c))/h 
    def g_b(h):
        return (d(a,b+h,c) - d(a,b,c))/h   
    def g_c(h):
        return (d(a,b,c+h) - d(a,b,c))/h 
    out = d(a,b,c)
    return (out,g_a(h),g_b(h),g_c(h))
