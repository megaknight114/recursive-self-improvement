# When does one-step RSI attain joint least squares?

Purely analytical results for the finite-task, noiseless, direct-selection setup. The objective throughout is terminal population loss. The per-round budget counts one exact fit and task repetition is allowed.

## Notation and the two gaps

Restrict to the span of the nonzero feature vectors, where the evaluation covariance C is positive definite. Let w* be the joint least-squares solution on that span. Write u_i = x_i / ||x_i||, b_i = (y_i − x_iᵀw*) / ||x_i||, P_i = I − u_i u_iᵀ and e = w − w*. Then

    V(e) = R(w) − R* = eᵀCe,
    e ↦ P_i e + b_i u_i.

The greedy selector minimizes the next V. From the first update onward, the previously fitted task can be repeated with zero change. Hence V_t is nonincreasing for t ≥ 1 and the deterministic asymptotic price exists for every fixed initialization and tie ordering. At budget T the price above joint least squares is V_T. The cost of short foresight is V_T minus the least terminal excess over all length-T task sequences from the same state. This cost lies between zero and V_T.

## Every finite horizon can be exactly optimal

Suppose all normals lie along axes of an orthonormal basis. In coordinate j let B_j be the finite set of attainable reset values y_i/(signed length of x_i). C is diagonal in this basis, with diagonal entries λ_j > 0. The contribution of coordinate j to V at initialization is c_j = λ_j(w_{0j}−w*_j)². Its best attainable contribution after any update to that coordinate is d_j = λ_j dist(w*_j,B_j)². A visit to j can collect its gain g_j = c_j−d_j independently of other coordinates.

For T ≥ 1, the exact minimum terminal excess equals

    V_0 − max_{nonempty I, |I| ≤ T} ∑_{j∈I} g_j.

Any sequence visiting I has this lower bound, and optimal resets with repeated last task attain it. Greedy collects the largest remaining positive gain first. When none remains it can keep the last coordinate at its best reset value. If all gains are negative initially, the mandatory first update collects the least negative gain and can be repeated. Zero-gain ties have no effect on terminal loss. Thus greedy attains this formula at every T with any fixed tie ordering. If w*_j belongs to B_j for every j, the price becomes zero in at most d rounds for every initialization. Conversely, positive price can coexist with zero planning cost: in one dimension, equal masses at labels ±1 with x=1 yield R*=1 and post-update R=2 under every possible policy at every positive budget.

## Sharp classification under isotropic evaluation

Suppose C = cI on the effective span, c>0. Euclidean projection geometry gives

    V(e) − V(P_i e + b_i u_i) = c[(u_iᵀe)² − b_i²].

Let J_ε = {i: |b_i| ≤ ε}. When J_ε is nonempty set γ_ε = min_{||v||=1} max_{i∈J_ε} (u_iᵀv)². This number is positive precisely when those normals span the effective space. Comparison to the best task in J_ε gives, for γ_ε>0,

    V_{t+1} ≤ (1−γ_ε)V_t + c ε²,
    V_t ≤ (1−γ_ε)^t V_0 + [1−(1−γ_ε)^t] c ε² / γ_ε.

In particular, the asymptotic price vanishes from every initialization if and only if the normals with b_i=0 span the effective space. Sufficiency uses ε=0 above. To prove necessity when J_0 is nonempty and fails to span, choose a nonzero e perpendicular to all its normals, with ||e|| < min_{i∉J_0}|b_i|. All tasks in J_0 leave w*+e fixed, and all other tasks strictly increase V. Every tie ordering therefore stays at positive price. If J_0 is empty, every exact fit lies at Euclidean distance at least min_i |b_i| from w*. The proof applies to finite task sets and a fixed evaluation distribution. Joint realizability of all tasks is not required.

A sharper description of the possible limit points follows from the same identity. Define K = {e: |u_iᵀe| ≤ |b_i| for all i}. Since V_t converges, the one-step decrease tends to zero. Continuity and finiteness imply all accumulation points belong to K and to the union of the task hyperplanes. K is bounded because all normals together span. This yields the additional upper bound c max_{e∈K} ||e||², which can retain task-specific residuals. It does not assert that every boundary point is reachable.

## General covariance and the role of orientation

For every positive definite C, any post-update state satisfies the lower bound

    V_t ≥ min_i b_i² / (u_iᵀ C⁻¹u_i),  t ≥ 1.

This follows by minimizing eᵀCe on each hyperplane u_iᵀe=b_i. For a fixed finite pool the right side is positive if no task passes through w*. It is independent of foresight.

For a nonempty subset J define a measure of its one-step directional coverage in the actual risk metric,

    ρ_J = max_{||v||_C=1} min_{i∈J} ||P_i v||_C²,
    η_J = max_{i∈J} |b_i| ||u_i||_C.

If ρ_J < 1, comparison to the task minimizing the homogeneous projection norm at e, followed by the triangle inequality, gives

    √V_{t+1} ≤ √ρ_J √V_t + η_J,
    lim_{t→∞} V_t ≤ η_J² / (1−√ρ_J)².

Thus nearly fitted tasks with directions that uniformly contract the evaluation norm suffice even if C is anisotropic. For an elementary sufficient test, put κ=λ_max(C)/λ_min(C). Since ||P_i e + b_i u_i||² = ||e||²−(u_iᵀe)²+b_i², for J_ε as above,

    V_{t+1} ≤ κ(1−γ_ε) V_t + λ_max(C) ε².

It gives a nonvacuous limiting upper bound when κ(1−γ_ε)<1. These general tests are sufficient, not necessary. Having a spanning set of exact tasks is still necessary for zero price from every initialization: if it does not span, small perturbations orthogonal to the exact-task normals are fixed by these tasks, while every inexact task takes the state a positive distance from w*. If there are no exact tasks, use the hyperplane floor above.

When the exact-task normals span, cycling through any spanning collection of exact tasks attains zero asymptotic price for arbitrary C. The Euclidean operator norm of one full cycle is strictly below one. Otherwise some unit vector would preserve its norm at every orthogonal projection, hence it would be perpendicular to every normal in the collection. Thus in this class a positive limiting greedy price can be attributed entirely to short foresight at the level of attainable asymptotic risk.

## Complete two-direction threshold (away from the tie boundary)

Consider two consistent tasks with unit normals, positive evaluation weights p₁≥p₂, and k=|u₁ᵀu₂|∈(0,1). Work on their two-dimensional span and translate their intersection to zero. After fitting task 1 the error is on its fit line L₁. Its loss there is p₂(1−k²)||e||². Switching to task 2 shrinks the Euclidean norm by k and leaves only the first task's residual, with loss p₁(1−k²)k²||e||². The switch therefore multiplies risk by p₁ k² / p₂. In the reverse direction the factor is p₂ k² / p₁.

If k² < p₂/p₁, both factors are below one. From either line greedy alternates until it reaches the intersection or approaches it, and its asymptotic price is zero from every start. If k² > p₂/p₁, every nonzero state on L₁ is a strict greedy trap: switching increases loss. Switching away and back nevertheless multiplies risk by k⁴ < 1. Repetition of these two steps attains zero asymptotic price. At equality the first switch ties with staying on L₁; a fixed ordering favoring task 1 traps the state, while one favoring task 2 allows alternation and convergence. The boundary quantifies both the alignment of task normals and the imbalance of evaluation weights. For unequal feature lengths replace p_i by p_i||x_i||² in the ratios.

## Scope

These are statements about terminal empirical population risk in the specified linear exact-fit model. The isotropic classification concerns every initialization; an exceptional initialization may succeed when the universal condition fails. Near-zero asymptotic price uniformly bounds the absolute terminal benefit of longer foresight asymptotically, but does not imply exact optimality at finite budgets. The distribution conditions above have not been assumed or verified for Yearbook.
