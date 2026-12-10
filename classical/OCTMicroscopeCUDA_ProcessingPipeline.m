%% Scanning Parameters and File I/O
clear;
tic;
fname = ['GOT1-81R_OD_Macula_3x0mm_600x100_XFAST_20261111T122605_0_1_0_raw.dat'];
m = memmapfile(fname,'Format','uint16');

%
numA = 600;     % A-line number
numF = 106;
numB = 1200;
numAvg = 1;
numBG = 400;
numZ = 2048;    %Elements of linear CCD camera

% Background Spectrum
% Load BG data...
m.offset = 0;
m.Repeat = numBG*numZ;
background = m.data;
background = reshape(background,numZ,[]);
% background_g = mean(gpuArray(background),2);

% Load valid frame data (including flybacks)...
numAF = numA + numF;
numI = numBG + 400 + 35;
res_tot = numAF * numB * numAvg;
m.offset = numI*numZ*2;     % int16 is 2 bytes...
m.Repeat = res_tot*numZ;
raw = m.data;
raw = reshape(raw, numZ, numAF, []);
raw(:,numA+1:numAF,:) = [];

timewasted = toc

%% Preprocess
[Hb,Ha]=butter(4,0.02);
bg_raw = mean(background, 2);
bg_avg = filtfilt(Hb, Ha, bg_raw); % the smoothed averaged spectrum

% recon = filtfilt(b,a,double(background));%the smoothed averaged spectrum
% recon = (single(gausswin(numZ,1.0)));   %2.2
% recon = recon * numZ / sum(recon);
% recon_g = gpuArray(single(recon));
wnd = taylorwin(numZ,3,-30);
wnd = wnd * numZ / sum(wnd);

plot(bg_raw);
hold on
plot(wnd/max(wnd)*800);
hold off

%% Spectrum Parameters
% For FFT resampling: equal interval in frequency domain
c0 = 768.819;
c1 = 0.083515;
c2 = -5.12112e-6;
c3 = -1.35994e-10;
p = (0:numZ-1)';
lambda = c0 + c1*p + c2*p.^2 + c3*p.^3;
kk = 1 ./ lambda;
kk_lin = linspace(kk(1), kk(end), numZ)';

%%
% Dispersion compensation
c2a = -16.0;
c2 = c2a * 1e-6;
c3a = +1.0;
c3 = c3a * 1e-9;
fdd = (0:numZ-1)';
fc = numZ/2;
gc = exp(-1i* (c2*(fdd-fc).^2  + c3*(fdd-fc).^3)); 
% gc_g = gpuArray(single(gc));


% Start FFT process
sc = 2; % For FFT interpolation
distmat = (051*sc+1):+1:(650*sc);
% distmat = (370*sc):-1:(20*sc+1);   % Raw OCT is flipped - EDI mode...
distlen = length(distmat);
dz = 1/(kk_lin(1)-kk_lin(end))*numZ/(numZ-1)/sc / 1.34 / 2 / 1e3;


frameS_2D = zeros(numA,numB);
frameS_3D = zeros(distlen,numA,numB,'single');
skip = 0;
counter = 0;
for slow = 1:numB
    frame_raw = double(raw(:, ((slow-1)*numA*numAvg + 1)+skip : (slow)*numA*numAvg+skip));

%     bg_raw = mean(frame_raw,2);
%     bg_avg = filtfilt(Hb, Ha, bg_raw); % the smoothed averaged spectrum

    frame = (frame_raw - bg_raw) ./ bg_avg;
    frame = interp1(kk, frame, kk_lin, 'spline');
    frame = frame .* gc .* wnd;
    
    frame = fft(frame, sc*numZ, 1);
    frameS = abs(frame(distmat,:));
%     imagesc(log(frameS));
%     colormap(gray);

    frameS = reshape(frameS,distlen,numA,numAvg);
    frameS = mean(frameS,3);
    
    lineS = sort(frameS, 'descend');
    lineS = mean(log(lineS(1:100, :)));

    frameS_2D(:,slow) = gather(lineS);
    frameS_3D(:,:,slow) = gather(frameS);

    current = gather(frameS);
    
    imagesc(log10(current),[-1.0 1.0]);
    colormap(gray);
    
    title(['position =  ',num2str(slow)]);
    drawnow;
end

%%
% current = fliplr(frameS_2D');
% imagesc(current, [0.0 1.2]);
% axis image
% axis off
% drawnow;
% 
% tifName = [fname(1:end-7) 'VP.tif'];
% saveTiffStack(tifName, current, [0.0 1.2]);

tifName = [fname(1:end-13) 'OCT.tif'];
saveTiffStack(tifName, frameS_3D);