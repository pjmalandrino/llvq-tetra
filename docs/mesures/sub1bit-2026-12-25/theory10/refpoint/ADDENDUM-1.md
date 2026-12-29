# Addendum 1: which 1.0 b/w container is N2. Written before any restored set of N2 is read
The code check stopped N2 at 14:55: the weights named in LINES.md, `theory/untrained/b1.0` (container calibrated on 12
windows), read 1.39599 nat on the bench's 32 validation windows, not 1.24341. The stored 1.24341 belongs to another
container of the same rate, `theory7a/w/Q06` (same builder, 32 calibration windows), which is the one the bench and the
journal use. The order gave the path of the first and the number of the second. N2 is now `theory7a/w/Q06`: only it can
pass the check that was sealed. Its weights' hash is compared with the stored run's as well. Nothing else changes: lots,
sizes, methods, statistic, lines, odds. The PRICE and DRY lots already exclude the 32 calibration chunks and the 2 held
out. Read so far of N2: the KL of the wrong container's anchor, and of no set that enters a line (the check also computes the
restoration of group 1, which was neither printed nor saved).
