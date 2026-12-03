clc; clear; close all;

% ============================================================
% STEP 8: INT8 Quantization (Calibration + Simple Validation)
% Validation uses imdsTest readimage (no table/cell issues)
% ============================================================

load('pneumoniaCNN_FPGA_candidate.mat','fpgaNetCandidate');

imageSize = [128 128];
inputSize = [imageSize 1];
rng(42);

% ---------- Convert to dlnetwork (remove output layers first) ----------
lgraph = layerGraph(fpgaNetCandidate);
names = string({lgraph.Layers.Name});

if any(names == "classOutput")
    lgraph = removeLayers(lgraph, "classOutput");
end
names = string({lgraph.Layers.Name});
if any(names == "softmax")
    lgraph = removeLayers(lgraph, "softmax");
end

netDL = dlnetwork(lgraph);

% ---------- Datastores ----------
trainPath = fullfile('dataset','train');
testPath  = fullfile('dataset','test');

imdsTrain = imageDatastore(trainPath, 'IncludeSubfolders',true, 'LabelSource','foldernames');
imdsTrain.ReadFcn = @(fn) preprocessImage(fn, imageSize);

imdsTest = imageDatastore(testPath, 'IncludeSubfolders',true, 'LabelSource','foldernames');
imdsTest.ReadFcn = @(fn) preprocessImage(fn, imageSize);

% ---------- Calibration subset ----------
numCalPerClass = 200;
tbl = countEachLabel(imdsTrain);
classes = tbl.Label;

calFiles = {};
for i = 1:numel(classes)
    idx = find(imdsTrain.Labels == classes(i));
    idx = idx(randperm(numel(idx)));
    take = idx(1:min(numCalPerClass, numel(idx)));
    calFiles = [calFiles; imdsTrain.Files(take)]; %#ok<AGROW>
end

imdsCal = imageDatastore(calFiles);
imdsCal.ReadFcn = @(fn) preprocessImage(fn, imageSize);

augCal = augmentedImageDatastore(inputSize, imdsCal, 'ColorPreprocessing','none');

% ---------- Quantize INT8 ----------
dq = dlquantizer(netDL, 'ExecutionEnvironment','MATLAB');

disp("Calibrating INT8 ranges...");
calibrate(dq, augCal);

disp("Creating quantized network...");
qNet = quantize(dq);

save('pneumoniaCNN_INT8.mat','qNet','dq');
disp("Saved: pneumoniaCNN_INT8.mat");

% ============================================================
% Validation (SAFE): loop through imdsTest (never returns table/cell)
% ============================================================

YTrue = imdsTest.Labels;
classNames = categories(YTrue);
numTest = numel(YTrue);

predIdx = zeros(numTest,1);

disp("Validating INT8 network on test set (safe loop)...");
for i = 1:numTest
    img = readimage(imdsTest, i);                 % 128x128x1 single
    dlX = dlarray(single(img), "SSC");            % single image
    dlX = dlarray(reshape(extractdata(dlX), [128 128 1 1]), "SSCB"); % make batch=1

    logits = predict(qNet, dlX);                  % logits from fc
    logits = extractdata(logits);

    [~, m] = max(logits, [], 1);
    predIdx(i) = m;
end

YPred = categorical(classNames(predIdx), classNames);

accQ = mean(YPred == YTrue);
fprintf('\nINT8 Test Accuracy (logits): %.2f %%\n', accQ*100);

figure;
confusionchart(YTrue, YPred);
title('Confusion Matrix - INT8 Quantized Network');