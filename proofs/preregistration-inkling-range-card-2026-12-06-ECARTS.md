# Deviations from the prereg of the range on a card (`preregistration-inkling-range-card-2026-12-06.md`)

The prereg is not edited.

## Deviation 1: the job does not print the commit of its image

Written on 2026-12-06 after the run, when the output was read.

The prereg says the image is rebuilt from the branch "at the commit the job prints". The job printed none:
`/src/COMMIT` is not in the runtime stage of the image, so `image-commit.txt` is empty and `llvq -v` reads
`0.1.4 (unknown)`.

What identifies the image instead: the launcher refuses unless the build Space is at the sha it is given, and it was
given `467a71f8a38f433a00227bcbaa570bc29fc40691`, the build of commit `981c7af6`. Its line `image 467a71f8...` is in
`docs/mesures/inkling-range-card-2026-12-06-brut/launch.txt`. No measurement depends on the missing line.

## Deviation 2: the first launch was refused, and the run is the second launch

The first launch, on 2026-12-06, was refused by the Hub with HTTP 402 for want of prepaid credit. No job was
created and nothing was measured. The run is the second launch of the same command, with the same image and the
same output directory, and it is not a retry in the sense of the prereg.
