#include <cuda_runtime.h>
#include "SpecularHighlightRemoval/ColorProcessing.h"
#include "SpecularHighlightRemoval/Clustering.h"

#include <climits>
#include <cstdio>
#include <vector>

namespace {

void checkCuda(cudaError_t error, const char *step)
{
    if(error != cudaSuccess)
        std::printf("CUDA error at %s: %s\n", step, cudaGetErrorString(error));
}

struct GpuPipeline
{
    int rows = 0;
    int cols = 0;
    int size = 0;

    unsigned char *dOriginal = nullptr;
    unsigned char *dMinimum = nullptr;
    unsigned char *dMaximum = nullptr;
    unsigned char *dRange = nullptr;
    unsigned char *dMask = nullptr;
    unsigned char *dSpecular = nullptr;
    unsigned char *dDiffuse = nullptr;
    float *dMinChromaticity = nullptr;
    float *dMaxChromaticity = nullptr;
    float *dRatioImage = nullptr;
    int *dCluster = nullptr;
    float *dMinCenters = nullptr;
    float *dMaxCenters = nullptr;

    std::vector<unsigned char> hMinimum;
    std::vector<unsigned char> hMask;
    std::vector<float> hMinChromaticity;
    std::vector<float> hMaxChromaticity;

    void allocate(int imageRows, int imageCols)
    {
        rows = imageRows;
        cols = imageCols;
        size = rows * cols;

        checkCuda(cudaMalloc(&dOriginal, size * 3), "alloc original");
        checkCuda(cudaMalloc(&dMinimum, size), "alloc minimum");
        checkCuda(cudaMalloc(&dMaximum, size), "alloc maximum");
        checkCuda(cudaMalloc(&dRange, size), "alloc range");
        checkCuda(cudaMalloc(&dMask, size), "alloc mask");
        checkCuda(cudaMalloc(&dSpecular, size * 3), "alloc specular");
        checkCuda(cudaMalloc(&dDiffuse, size * 3), "alloc diffuse");
        checkCuda(cudaMalloc(&dMinChromaticity, size * sizeof(float)), "alloc min chr");
        checkCuda(cudaMalloc(&dMaxChromaticity, size * sizeof(float)), "alloc max chr");
        checkCuda(cudaMalloc(&dRatioImage, size * sizeof(float)), "alloc ratio");
        checkCuda(cudaMalloc(&dCluster, size * sizeof(int)), "alloc cluster");
        checkCuda(cudaMalloc(&dMinCenters, 3 * sizeof(float)), "alloc min centers");
        checkCuda(cudaMalloc(&dMaxCenters, 3 * sizeof(float)), "alloc max centers");

        GPULoadRatio(size);
        GPULoadTempImages(size);

        hMinimum.resize(size);
        hMask.resize(size);
        hMinChromaticity.resize(size);
        hMaxChromaticity.resize(size);
    }

    void release()
    {
        cudaFree(dOriginal);
        cudaFree(dMinimum);
        cudaFree(dMaximum);
        cudaFree(dRange);
        cudaFree(dMask);
        cudaFree(dSpecular);
        cudaFree(dDiffuse);
        cudaFree(dMinChromaticity);
        cudaFree(dMaxChromaticity);
        cudaFree(dRatioImage);
        cudaFree(dCluster);
        cudaFree(dMinCenters);
        cudaFree(dMaxCenters);
        rows = cols = size = 0;
    }

    void process(const unsigned char *input, unsigned char *output)
    {
        const size_t totalPixels = static_cast<size_t>(size);
        const size_t rowBytes = static_cast<size_t>(cols);
        const size_t floatPitch = rowBytes * sizeof(float);
        const size_t clusterPitch = rowBytes * sizeof(int);

        checkCuda(cudaMemcpy(dOriginal, input, totalPixels * 3, cudaMemcpyHostToDevice), "upload image");

        GPUComputeMinMaxRange(dOriginal, dMinimum, dMaximum, dRange,
                              rowBytes * 3, rowBytes, rowBytes, rowBytes, rows, cols);

        checkCuda(cudaMemcpy(hMinimum.data(), dMinimum, totalPixels, cudaMemcpyDeviceToHost), "readback minimum");
        double sum = 0.0;
        for(int i = 0; i < size; ++i) sum += hMinimum[i];
        const float meanMinimum = static_cast<float>(sum / size);

        GPUComputePseudoChromaticity(dOriginal, dMinimum, dMinChromaticity, dMaxChromaticity, dMask,
                                     rowBytes * 3, rowBytes, floatPitch, floatPitch, rowBytes,
                                     meanMinimum, rows, cols);

        checkCuda(cudaMemcpy(hMask.data(), dMask, totalPixels, cudaMemcpyDeviceToHost), "readback mask");
        checkCuda(cudaMemcpy(hMinChromaticity.data(), dMinChromaticity, size * sizeof(float), cudaMemcpyDeviceToHost), "readback min chr");
        checkCuda(cudaMemcpy(hMaxChromaticity.data(), dMaxChromaticity, size * sizeof(float), cudaMemcpyDeviceToHost), "readback max chr");

        int minIndex = 0;
        int maxMinimumIndex = 0;
        int maxIndex = 0;
        float minValue = FLT_MAX;
        float maxMinimumValue = -FLT_MAX;
        float maxValue = -FLT_MAX;
        for(int i = 0; i < size; ++i) {
            if(hMask[i] != 1) continue;
            if(hMinChromaticity[i] < minValue) { minValue = hMinChromaticity[i]; minIndex = i; }
            if(hMinChromaticity[i] > maxMinimumValue) { maxMinimumValue = hMinChromaticity[i]; maxMinimumIndex = i; }
            if(hMaxChromaticity[i] > maxValue) { maxValue = hMaxChromaticity[i]; maxIndex = i; }
        }

        GPURunClustering(dMinChromaticity, dMaxChromaticity, dCluster, dMinCenters, dMaxCenters,
                         minIndex, maxIndex, maxMinimumIndex, floatPitch, floatPitch, clusterPitch, rows, cols);

        GPUComputeIntensityRatio(dCluster, dRange, dMaximum, dRatioImage, clusterPitch, rowBytes, rowBytes,
                                 floatPitch, meanMinimum, 0.5f, 3, 1, 3, 0.51f, 0.025f, rows, cols);

        GPUSeparateComponents(dOriginal, dSpecular, dDiffuse, dMaximum, dRange, dMask, dRatioImage,
                              rowBytes * 3, rowBytes * 3, rowBytes * 3,
                              rowBytes, rowBytes, rowBytes,
                              floatPitch, rows, cols);

        checkCuda(cudaMemcpy(output, dDiffuse, totalPixels * 3, cudaMemcpyDeviceToHost), "download output");
        checkCuda(cudaDeviceSynchronize(), "synchronize");
    }
};

GpuPipeline pipeline;

} // namespace

extern "C" void run_gpu(const unsigned char *input, int rows, int cols, unsigned char *output)
{
    if(pipeline.rows != rows || pipeline.cols != cols) {
        pipeline.release();
        pipeline.allocate(rows, cols);
    }
    pipeline.process(input, output);
}
