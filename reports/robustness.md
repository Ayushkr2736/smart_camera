| perturbation | correct auto | escalated | missed | WRONG auto | auto precision | unknown escalated |
|---|---|---|---|---|---|---|
| clean | 29 | 72 | 66 | **1** | 0.967 | 0.973 |
| blur_sigma4 | 10 | 39 | 118 | **1** | 0.909 | 0.938 |
| dark_25pct | 28 | 65 | 74 | **1** | 0.966 | 0.969 |
| overexposed | 21 | 66 | 81 | **0** | 1.0 | 1.0 |
| gaussian_noise | 8 | 38 | 122 | **0** | 1.0 | 1.0 |
| jpeg_q10 | 14 | 57 | 96 | **1** | 0.933 | 0.958 |
| rotate_90 | 3 | 6 | 159 | **0** | 1.0 | 1.0 |
| occlusion_30pct_centre | 9 | 47 | 112 | **0** | 1.0 | 1.0 |
| low_resolution_6x | 11 | 44 | 112 | **1** | 0.917 | 0.941 |
| distractor_patch | 23 | 71 | 73 | **1** | 0.958 | 0.971 |

| edge case | objects found | autonomous actions | status |
|---|---|---|---|
| empty_grey_bench | 0 | 0 | empty |
| black_frame | 0 | 0 | empty |
| white_frame | 1 | 0 | ok |
| random_noise | 0 | 0 | empty |
| wood_texture | 1 | 0 | ok |
| garbage_bytes | 0 | 0 | degraded |
