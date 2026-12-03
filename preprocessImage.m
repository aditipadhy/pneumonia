function imgOut = preprocessImage(filename, imageSize)
%PREPROCESSIMAGE Preprocess chest X-ray image for CNN/FPGA pipeline.
% Output: HxWx1, class single, range [0,1]

    img = imread(filename);

    % Convert to grayscale safely
    if ndims(img) == 3
        if size(img,3) >= 3
            img = rgb2gray(img(:,:,1:3)); % handles RGB/RGBA
        else
            img = img(:,:,1);
        end
    end

    img = im2single(img);

    % Mild contrast enhancement
    img = adapthisteq(img, 'ClipLimit', 0.01, 'Distribution', 'rayleigh');

    % Light denoise
    img = medfilt2(img, [3 3], 'symmetric');

    % Resize
    img = imresize(img, imageSize, 'Method', 'bilinear');

    % Clamp
    img = min(max(img, 0), 1);

    imgOut = reshape(img, [imageSize(1), imageSize(2), 1]);
end