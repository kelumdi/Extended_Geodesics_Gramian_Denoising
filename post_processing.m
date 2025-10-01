% this script inputs denoised Y, Cb, and Cr components. Then, it scalles
% the componnets, merge them, and transfer to produce RGB image.

clc;    close all;  clear all

rgb = imread('volcano_100.bmp');
rgb_noi = imread('volcano_100_noised.bmp');

YCbCr_noi = rgb2ycbcr(rgb_noi);

% computing maxs and mins for scalling 
mxCh1 = double(max(max(YCbCr_noi(:,:,1))));
mxCh2 = double(max(max(YCbCr_noi(:,:,2))));
mxCh3 = double(max(max(YCbCr_noi(:,:,3))));
mnCh1 = double(min(min(YCbCr_noi(:,:,1))));
mnCh2 = double(min(min(YCbCr_noi(:,:,2))));
mnCh3 = double(min(min(YCbCr_noi(:,:,3))));

% reading denoised components
Y_dnoi = readmatrix('denoised_Y.txt');
Cb_dnoi = readmatrix('denoised_Cb.txt');
Cr_dnoi = readmatrix('denoised_Cr.txt');

% scalling
Y_dnoi_0To1 = (Y_dnoi - min(min(Y_dnoi)))/max(max((Y_dnoi - min(min(Y_dnoi))))); 
Y_dnoi_minToMax = mnCh1 + Y_dnoi_0To1*(mxCh1 - mnCh1);

Cb_dnoi_0To1 = (Cb_dnoi - min(min(Cb_dnoi)))/max(max((Cb_dnoi - min(min(Cb_dnoi))))); 
Cb_dnoi_minToMax = mnCh2 + Cb_dnoi_0To1*(mxCh2 - mnCh2);

Cr_dnoi_0To1 = (Cr_dnoi - min(min(Cr_dnoi)))/max(max((Cr_dnoi - min(min(Cr_dnoi))))); 
Cr_dnoi_minToMax = mnCh3 + Cr_dnoi_0To1*(mxCh3 - mnCh3);

% merging and conversion to RGB
YCBCR_dnoi = uint8(cat(3,Y_dnoi_minToMax,Cb_dnoi_minToMax,Cr_dnoi_minToMax));
rgb_dnoi = ycbcr2rgb(YCBCR_dnoi); 


subplot(1,3,1)
imshow(rgb)
title('Original')

subplot(1,3,2)
imshow(rgb_noi)
title('Noisy')

subplot(1,3,3)
imshow(rgb_dnoi)
title('Denoised')