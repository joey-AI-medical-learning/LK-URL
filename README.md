# LK-URL

# Usage
We provide code, models and training weights for Two datasets.{ [UCSF-PDGM](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/), and [BraTS2023](https://www.synapse.org/Synapse:syn51514055)}.


#### 1. Recommended dependencies:
```
Python = 3.8
Torch = 1.7.1
CUDA = 11.1
```

#### 2. Clone the repo.;

```
https://github.com/joey-AI-medical-learning/UniMoCo.git
```
#### 3. Put the data in './UniMoCo/data/';
#### 4. Training;
```
python train_segmentation.py    #for Brain segmentation training
``` 
#### 5. Testing;
```
python test_segmentation.py    #for Brain segmentation testing
```
# Citation
# Acknowledgements:
Our code is adapted from [Mctseg](https://github.com/mkang315/MCTSeg) and [MMMVit](https://github.com/qiuchengjian/MMMViT). Thanks for these authors for their valuable works.
