% this script saves Y-Cb-Cr decomposition of the noisy image into test files.
% Y, Cb, and Cr test files are then used by the eggd.py script as image inputs  

clc; close all; clear all;

rgb = imread('volcano_100_noised.bmp'); 

ycbcr = rgb2ycbcr(uint8(rgb)); % rgb to ycbcr decomposition

Y = ycbcr(:,:,1);
Cb = ycbcr(:,:,2);
Cr = ycbcr(:,:,3);

writematrix(Y,'noisy_Y.txt')
writematrix(Cb,'noisy_Cb.txt')
writematrix(Cr,'noisy_Cr.txt')