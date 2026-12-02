###########################################################################################################
# This code is written to show input images and corresponding labels from the PUCIT-OHUL dataset.         # 
#													  #
# The dataset was used in the paper:									  #
# Tayaba Anjum and Nazar Khan, "An attention based method for offline handwritten Urdu text recognition", #
# 17th International Conference on Frontiers of Handwriting Recognition (ICFHR 2020), Sep 7-10, 2020.	  #
#													  #
# For further details, please visit the project page at:            					  #
# http://faculty.pucit.edu.pk/nazarkhan/work/urdu_ohtr/index.html 					  #
#                                                                                                         #
# Authors: Tayaba Anjum and Nazar Khan (PUCIT)								  #
# Date:    September 6, 2020										  #
###########################################################################################################

import pandas as pd
import pickle as pkl
from matplotlib import pyplot as plt
import cv2

#This function makes a dictionary of all the unique characters in the labels file along with uniquely assigned numeric values to each different character.      
def load_dict(labelfile):
    df = pd.read_excel(labelfile)
    lexicon = {}
    key = 1
    for i in df.index:                               #Iteration over all labels/captions of training images.
      caption = df['Caption'][i]                     #Label/caption of i-th image.
      slen = len(caption)
      j = 0
      while(j<slen):
        ss = caption[j]                              #Iteration over characters in the label/caption of i-th image. 
        if ss not in lexicon:
            lexicon[ss] = int(key)                   #Set of unique characters with corresponding assigned labels. 
            print(str(lexicon[ss])+'\t'+ss)
            key = key + 1
        j = j + 1
      i = i + 1
    return lexicon

#This function loads all the images from the imgfolder and corresponding labels of each image from labelfile.
#According to the dictionary, labels are converted into numeric sequence. 
def load_data(imgfolder,labelfile,dictionary):  
    ImagesLabels = []
    InputImages = {}
    count = 0
    df = pd.read_excel(labelfile)
    split_ch = '-'
    n = 0
    for i in df.index:
      line = df['Num'][i]                             #To read name of i-th image from labelfile. 
      caption = df['Caption'][i]                      #To read label caption of i-th image from labelfile.
      slen=len(caption)
      image_file = imgfolder + line.strip() + '.png'  #To make complete path by appending folder name, image name and image ext. 
      img = cv2.imread(image_file,-1)
      if img is None:
        print(image_file+' not available')
      else:
        if len(img.shape)>2:
          img = cv2.cvtColor(img.astype('float32'), cv2.COLOR_BGR2GRAY)             #Convert to grayscale image.
        
        img=cv2.resize(img, dsize=(800,100), interpolation = cv2.INTER_AREA)        #Image resize.
        
        caption = caption[::-1]	#To handle right-to-left nature of Urdu

        print("----------------------------------------------")
        print(image_file)
        print("Ground-truth string: "+caption)                                 
        
        InputImages[count] = img
        count = count+1
        w_list = []
        w = 0
        while(w < slen):
          ss = caption[w]
          if ss in dictionary:          
            w_list.append(dictionary[ss]) #To access numeric value corresponding to Urdu character from the dictionary.
          w = w + 1        
        xx = w_list[::-1] 	#Take inverse of sequence to align sequence of numeric values with image pixels, as Urdu is read from right to left.
        xx.append(0) 		#0 is appended after each line to represent end of line character. 
        ImagesLabels.append(xx)
        n = n + 1
        print("Ground-truth in numeric representation: "+str(xx).strip('[]'))

        # Set following condition to False in order to load all data without visualizing each image and ground-truth
        if True:
          print("Close the image to see the next image or press Ctrl-C to exit from terminal.")
          plt.imshow(img, cmap="gray")
          plt.title((str(xx).strip('[]')+"\n"+caption), color='b')
          plt.axis('off')
          plt.show()
        
        print("----------------------------------------------")
    print(n)
    return InputImages, ImagesLabels  

#Load dictionary and data.
#CAUTION: Dictionary is always made from train_labels.xlsx.
#Do not change this even when generating a pickle file for testing data.
worddicts = load_dict('train_labels.xlsx')

#Load images and ground-truth
for mode in ['test', 'train']:
  images,labels = load_data(mode+'_lines/',mode+'_labels.xlsx',worddicts)
  
  if False:
    #Create/open pickle file to save images along with corresponding labels.
    outFile = mode+'_images.pkl'
    outFile2 = mode+'_labels.pkl'
    oupFp_feature = open(outFile,'wb')
    oupFp_feature2 = open(outFile2,'wb')
    pkl.dump(images,oupFp_feature)
    pkl.dump(labels,oupFp_feature2)
    oupFp_feature.close()
    oupFp_feature2.close()
