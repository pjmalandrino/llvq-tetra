# Law v4 in kernel form: an equivalent writing, no new content (Sun Dec 27 08:20:02 CET 2026)
Written by the main session from a proposal of the operator's second reader. v4/V4.md (frozen, sha256 aa771a3e...)
is not edited and nothing here changes a prediction: this is v4 with one object in place of two numbers.

## The object
For a coded group k, eps_k(x) is its residual error at input stream x (the error with its explained part removed,
as in V4.md). Define the kernel, with the inner product summed over tokens and channels,
    K_k(x, y) = < eps_k(x), eps_k(y) >,      x = h_k (clean stream),  y = h_k + d_k (displaced stream).
The 2 x 2 Gram matrix [[K(x,x), K(x,y)], [K(x,y), K(y,y)]] is positive semi-definite. Everything v4 reads is in it:
    memory          c   = K(x,y) / K(x,x)
    energy          r2  = K(y,y) / K(x,x)
    direction kept  rho = K(x,y) / sqrt(K(x,x) K(y,y)),      so c = sqrt(r2) * rho
    fresh energy    r2 - c^2 = det(Gram) / K(x,x)^2          (the Schur complement, never negative)
    exact identity  eps(y) = c eps(x) + sqrt(r2 - c^2) |eps(x)| z,   z a unit field orthogonal to eps(x)
    polarisation    |eps(y) - eps(x)|^2 / |eps(x)|^2 = 1 + r2 - 2c  (the I2 of the unifier, journal 170)
The identity is exact for the true z. v4's ONLY approximation in this term is to replace z by a blind draw with the
residual's covariance shape. Limits: K(x,y) = K(y,y) = K(x,x) gives K0, the published recursion without interaction.

## What the kernel form makes plain (measured facts, with their status)
- Reading c and r2 on the coded group alone is reading the Gram matrix at the displacement the law predicts. V5 of
  the duel says the diagonal K(y,y) read this way matches the assembled one within .79 to 1.27 on 25 arms (point 175).
- The blind draw is where the direction is lost: v4's mean part carries 20 to 37 % of the interaction energy on
  ordinary quantizers, 72 to 83 % at .5 b/w (point 175). A projection on more than one direction (the span of
  eps(x) and of the transported error T) is the natural next rank; NOT tested, and the bench's noise floor is 5 %.
- Development data of the token shuffle (Qwen3-0.6B, post hoc, point 176 and wgptq/PREDICT-ODD.md): at small
  displacement rho is the same under the true d, its opposite, another token's d and an isotropic one, while r2 is
  below 1 under d and above 1 under -d. So the structure sits in the DIAGONAL K(y,y), at first order in d (odd), not
  in a direction-dependent rotation (which would be even in d). In kernel words: the first derivative of K(y,y)
  along the true inherited error is negative, d/ds K(h + s d, h + s d) at s = 0 equal to 2 < eps, J_eps d > < 0.
  Status: one model, development, lines O1 to O4 frozen for the second family before reading it.
- Open, and the real subject: WHY K has these values. Nothing here derives c or r2 from the weights.
