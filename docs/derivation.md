# Flow-coordinate verification and prior-art boundary

The invariant is already published in Mixwell section 4.1 (page 7).
The following calculations verify the task's formulation independently.
They do not establish a new analytical flow solution.

For the reverse direction e=(a-b)/L, Q=[e,rot90(e)], q0=Q^T(p-b)/eps,
the body ODE is q'=(K-I)e_x and ell=L/eps. The displacement is
eps Q(q1-q0+ell e_x); the point p=b must move by a-b. The zero-length
application wrapper returns identity before calling the segment SDF.

Write R=hypot(x,y), S=hypot(1,R). The body stream function is -h with
h=yR/S. Differentiating gives x'=-R/S-y^2/(RS^3), y'=xy/(RS^3), so
dh/ds=h_x(-h_y)+h_y h_x=0 away from the cusp. The center is a fixed point.
Squaring h yields z^2+(x^2-h^2)z-h^2(x^2+1)=0 for z=y^2.
For x^2>=h^2 recover y with
sign(h)|h|sqrt(2(x^2+1)/(hypot(x^2+h^2,2h)+x^2-h^2)); this avoids
cancellation and avoids explicitly squaring h in the numerator.
For x^2<h^2 use the positive quadratic root directly.

At h!=0, V=h_y>0 and T(x,h)=integral_0^x 1/V(xi,h) dxi satisfies T'= -1
along trajectories. To verify near-axis quadrature, substitute
xi=sqrt(|h|) sinh(u); this resolves the narrow central interval without
discarding nonzero h. R2 compares this independent quadrature+Brent solution
against both 2D DOP853 and a 1D DOP853 ODE. Numerical errors are saved in
`outputs/baseline/invariant_validation.json`.

On h=0, integrate in log z with A(z)=sqrt(1+z^2)-asinh(1/z).
A(exp u)=hypot(1,exp u)+u-log1p(hypot(1,exp u)), which avoids overflowing
1/z. Positive x uses A(z1)=A(z0)-ell; negative x uses +ell.
Positive x remains positive at finite exact time. Long-axis tests reveal why
an uncapped absolute-tolerance ODE solve can violate that property.

The coordinate change (x,y)->(T,h) has determinant T_x|h * h_y=1.
An invertible approximation Ttilde instead has j=V*Ttilde_x and its flow
determinant is j(q0)/j(q1). Thus same-table inversion can preserve h and
reversibility while still distorting area. Piecewise linear T has one-sided
derivatives and seams, so no global smooth symplectic claim follows from it.
The bound 2*delta/(1-delta) needs a proved global |j-1|<=delta<1; finite
samples provide only empirical diagnostics.

Masking displacements gives J=I+m J_d+d grad(m)^T. Even a constant
intermediate m does not in general preserve determinant one. We measure
B0/B2 masked and unmasked separately; differences of absolute error
quantiles are not additive decompositions of physical error.

The published insertion map I(q)=sqrt(1+1/R^2)q relates these coordinates
to cylinder coordinates. Cylinder stream function Y(1-1/(X^2+Y^2))
pulls back to yR/sqrt(1+R^2)=h. Main equation (24) and the supplement
already supply the corresponding time-inversion solution. Potential research
value is limited to numerical representation, stability, approximation and
GPU cost, to be demonstrated against the actual strong baselines.
