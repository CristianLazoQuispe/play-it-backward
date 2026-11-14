# Example clips (WLASL)

Six isolated ASL signs from **WLASL** (Li et al., WACV 2020), used as one-click examples of the demo.
Each is one sign of an ASL-Citizen-Rev38 reversal pair, so its reversed clip has an expected answer
(the mate).

| File | Sign | Mate | WLASL video id | Original source |
|---|---|---|---|---|
| `wlasl_44912_PROMOTE.mp4` | PROMOTE | DEMOTE | 44912 | aslpro |
| `wlasl_09321_CARRY.mp4` | CARRY | BRING | 09321 | asldeafined |
| `wlasl_67262_SUNSET.mp4` | SUNSET | SUNRISE | 67262 | ASL-LEX |
| `wlasl_67480_CEREAL.mp4` | CEREAL | DRY | 67480 | ASL-LEX |
| `wlasl_29134_IMPROVE.mp4` | IMPROVE | DECLINE | 29134 | asl5200 |
| `wlasl_32824_LEND.mp4` | LEND | BORROW | 32824 | SignSchool |

`examples.csv` lists the original URL of each clip as recorded in WLASL.

**What was changed.** The clips are WLASL's 256×256 videos re-encoded to H.264 (same frames, no
audio) so that browsers play them. Each `.npz` holds the clip's 96-point whole-body pose, extracted
from the original WLASL file with the paper's extractor (rtmlib RTMW, `performance` mode), so the
demo answers without running pose estimation.

**Licence.** WLASL is distributed under the Computational Use of Data Agreement v1.0
(`LICENSE-C-UDA-1.0.md`), for academic and computational use only; no commercial use. These clips and
their keypoints are redistributed under the same agreement, which binds any recipient. The videos were
collected by WLASL from public ASL dictionaries and remain the property of their original owners. If
you own one of these clips and want it removed, open a discussion on this Space.

None of these clips belongs to ASL-Citizen, and none was used to train the models.

**Cite WLASL:**

```bibtex
@inproceedings{li2020word,
  title     = {Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and
               Methods Comparison},
  author    = {Li, Dongxu and Rodriguez, Cristian and Yu, Xin and Li, Hongdong},
  booktitle = {The IEEE Winter Conference on Applications of Computer Vision},
  pages     = {1459--1469},
  year      = {2020}
}
```
