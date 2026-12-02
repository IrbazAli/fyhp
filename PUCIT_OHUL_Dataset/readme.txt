PUCIT-OHUL: PUCIT Offline Handwritten Urdu Lines Dataset
--------------------------------------------------------
 
The PUCIT-OHUL dataset is a multiple writing style Urdu dataset written by 100 writers. The development of the dataset was undertaken by Computer Vision and Machine Learning Group, Punjab University College of Information Technology (PUCIT), Lahore, Pakistan under the supervision of Tayaba Anjum and Nazar Khan. The dataset can be used in different research areas related to text and handwriting recognition. This archive contains version 1.0 of the dataset. It is freely available for researchers subject to "Terms of Use" below.

The dataset was collected as part of the paper "Attention based recognition of offline handwritten Urdu text" presented at ICFHR2020.
Project webpage: http://faculty.pucit.edu.pk/nazarkhan/work/urdu_ohtr/index.html

To load the dataset using Python, use the command "python data_prep.py".

Date of dataset upload: September 6, 2020

Training set
------------
The "train_lines" folder contains 6489 sample line images.
The excel file "train_labels.xlsx" contains groundtruth coresponding to each text line image.

Testing set
-----------
The "test_lines" folder contains 912 sample line images.
The excel file "test_labels.xlsx" contains groundtruth coresponding to each text line image.

Overview
--------
7,309 offline handwritten Urdu text lines extracted from handwritten text pages.
78,870 words written by 100 different writers.
98 unique Urdu characters.
Pages were scanned at 200 resolution.
100 undergraduate students between the ages 20-24 years were requested to submit any handwritten Urdu text, and a corresponding ground-truth text file.
No restriction on pen type, page type, and ink colour.
No restriction on what to write.
Pages scanned at 200 DPI and text lines manually segmented.
Text line images have not been deskewed.
Submitted ground-truth was thoroughly checked and corrected/completed by a team of 3 persons.

Terms of Use
------------
This dataset can be used for non-commercial research purpose only. If you use this dataset or publish material based on this dataset, we request you to include a reference to the following paper.

Tayaba Anjum and Nazar Khan, An attention based method for offline handwritten Urdu text recognition, 17th International Conference on Frontiers of Handwriting Recognition (ICFHR 2020), Sep 7-10, 2020.

Bibtex:
@inproceedings{anjum2020urdu_ohtr,
    author = {Anjum, Tayaba and Khan, Nazar},
    title = {{An attention based method for offline handwritten Urdu text recognition}},
    booktitle = {International Conference on Frontiers in Handwriting Recognition (ICFHR)},
    month = {September},
    year = {2020},
}

Contact
-------
In case of any queries, please contact at given email addresses:
nazarkhan@pucit.edu.pk
phdcsf14m005@pucit.edu.pk

Acknowledgments
---------------
This work was supported by the Higher Education Commission (Pakistan) under Grant 8329/Punjab/NRPU/R&D/HEC/2017. We thank the undergraduate students at University of Management and Technology (UMT) for agreeing to become scribes for our dataset. We also thank Bilal Rasheed and Faizan Saleem for the tedious process of ground-truth annotations and corrections.

