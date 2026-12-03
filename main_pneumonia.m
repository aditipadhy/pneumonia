%% 
clc;
clear;
close all;

% ============================================================
%   PNEUMONIA DETECTION (MATLAB CNN) - FPGA-FRIENDLY PIPELINE
% ============================================================

imageSize   = [128 128];
inputSize   = [imageSize 1];
rng(42);

trainPath = fullfile('dataset','train');
valPath   = fullfile('dataset','val');
testPath  = fullfile('dataset','test');

% -------------------- LOAD TRAIN DATA --------------------
imdsTrainAll = imageDatastore(trainPath, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

imdsTrainAll.ReadFcn = @(fn) preprocessImage(fn, imageSize);

disp('Training images per class (original):');
disp(countEachLabel(imdsTrainAll));

% -------------------- VALIDATION DATA --------------------
useProvidedVal = isfolder(valPath);

if useProvidedVal
    imdsValProvided = imageDatastore(valPath, ...
        'IncludeSubfolders', true, ...
        'LabelSource', 'foldernames');
    imdsValProvided.ReadFcn = @(fn) preprocessImage(fn, imageSize);

    % If provided val is too small, split from train instead (more stable)
    tblVal = countEachLabel(imdsValProvided);
    tooSmallVal = any(tblVal.Count < 30);  % threshold you can change

    if tooSmallVal
        warning('Provided validation set is very small; splitting validation from training instead.');
        valFraction = 0.15;
        [imdsTrain, imdsVal] = splitEachLabel(imdsTrainAll, 1 - valFraction, 'randomized');
    else
        imdsTrain = imdsTrainAll;
        imdsVal   = imdsValProvided;
    end
else
    valFraction = 0.15;
    [imdsTrain, imdsVal] = splitEachLabel(imdsTrainAll, 1 - valFraction, 'randomized');
end

disp('Training images per class (used for training):');
disp(countEachLabel(imdsTrain));
disp('Validation images per class:');
disp(countEachLabel(imdsVal));

% -------------------- CLASS WEIGHTS (aligned with class order) --------------------
tbl = countEachLabel(imdsTrain);
classes = tbl.Label;  % this is the correct class order
counts  = tbl.Count;

w = sum(counts) ./ (numel(counts) * counts);
classWeights = double(w);

disp('Class weights used (aligned):');
for i = 1:numel(classes)
    fprintf('  %s : %.4f\n', string(classes(i)), classWeights(i));
end

% -------------------- SAFE DATA AUGMENTATION --------------------
augmenter = imageDataAugmenter( ...
    'RandRotation', [-5 5], ...
    'RandXTranslation', [-3 3], ...
    'RandYTranslation', [-3 3]);

augImdsTrain = augmentedImageDatastore(inputSize, imdsTrain, ...
    'DataAugmentation', augmenter, ...
    'ColorPreprocessing', 'none');

augImdsVal = augmentedImageDatastore(inputSize, imdsVal, ...
    'ColorPreprocessing', 'none');

% -------------------- CNN ARCHITECTURE --------------------
layers = [
    imageInputLayer(inputSize, 'Name','input')

    convolution2dLayer(3, 16, 'Padding','same', 'Name','conv1')
    batchNormalizationLayer('Name','bn1')
    reluLayer('Name','relu1')
    maxPooling2dLayer(2, 'Stride',2, 'Name','pool1')

    convolution2dLayer(3, 32, 'Padding','same', 'Name','conv2')
    batchNormalizationLayer('Name','bn2')
    reluLayer('Name','relu2')
    maxPooling2dLayer(2, 'Stride',2, 'Name','pool2')

    convolution2dLayer(3, 64, 'Padding','same', 'Name','conv3')
    batchNormalizationLayer('Name','bn3')
    reluLayer('Name','relu3')
    maxPooling2dLayer(2, 'Stride',2, 'Name','pool3')

    convolution2dLayer(3, 128, 'Padding','same', 'Name','conv4')
    batchNormalizationLayer('Name','bn4')
    reluLayer('Name','relu4')

    dropoutLayer(0.4, 'Name','drop')

    fullyConnectedLayer(2, 'Name','fc')
    softmaxLayer('Name','softmax')

    classificationLayer('Name','classOutput', ...
        'Classes', classes, ...                % IMPORTANT: aligned order
        'ClassWeights', classWeights)          % IMPORTANT: aligned order
];

% -------------------- TRAINING OPTIONS --------------------
options = trainingOptions('adam', ...
    'InitialLearnRate', 1e-4, ...
    'MaxEpochs', 20, ...
    'MiniBatchSize', 32, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augImdsVal, ...
    'ValidationFrequency', 50, ...
    'ValidationPatience', 5, ...
    'Verbose', true, ...
    'Plots', 'training-progress');

% -------------------- TRAIN NETWORK --------------------
net = trainNetwork(augImdsTrain, layers, options);

% -------------------- SAVE TRAINED MODEL --------------------
save('pneumoniaCNN.mat', 'net');

% -------------------- LOAD TEST DATA --------------------
imdsTest = imageDatastore(testPath, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');
imdsTest.ReadFcn = @(fn) preprocessImage(fn, imageSize);

disp('Test images per class:');
disp(countEachLabel(imdsTest));

% -------------------- TEST NETWORK --------------------
predLabels = classify(net, imdsTest, 'MiniBatchSize', 32);
trueLabels = imdsTest.Labels;

acc = mean(predLabels == trueLabels);
fprintf('\nTest Accuracy: %.2f %%\n', acc * 100);

figure;
confusionchart(trueLabels, predLabels);
title('Confusion Matrix - Pneumonia Detection');

% -------------------- SINGLE IMAGE TEST --------------------
testImageFile = 'test_image.jpg';
if isfile(testImageFile)
    img = preprocessImage(testImageFile, imageSize);
    pred = classify(net, img);
    fprintf('Prediction for %s: %s\n', testImageFile, string(pred));
else
    fprintf('Single-image test skipped: %s not found.\n', testImageFile);
end