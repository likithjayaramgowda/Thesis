# Surface defect inspection, and an audit of my own results

For my master thesis I built a system that finds surface defects in manufacturing images. A YOLOv8n detector draws boxes around defects and a MobileNetV3-Large classifier names them, trained separately on three public datasets covering steel strip, textured surfaces and industrial parts. You can [try it in your browser](https://defect-inspection-bk0.pages.dev/): the models run on your own device, so no image is uploaded. I also packaged them as a Docker API.

On the NEU-DET steel dataset the classifier reaches 0.9862 accuracy with near-duplicate test crops removed, but the detector misses 31% of labelled defect boxes. Naming a defect turned out to be much easier than locating it, and I show those misses on a [Where it fails](https://defect-inspection-bk0.pages.dev/failures.html) page.

After submitting, I audited my work and found real problems. Test images had leaked into training on one dataset (365 of 501 for the detector), and one benchmark had run the wrong model file. I re-scored on clean data, redid the benchmark and published the corrections alongside the original results.

Sources, in the [project repository](https://github.com/likithjayaramgowda/Thesis): `results/corrected/neu_det_clean_rescore.csv`, `results/corrected/failure_counts.csv`, `results/corrected/ksdd2_leakage_counts.csv`.
