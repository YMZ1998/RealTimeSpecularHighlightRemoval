#include <opencv2/opencv.hpp>
#include "SpecularHighlightRemoval/SpecularHighlightRemoval.h"

#include <chrono>
#include <cstdio>

extern "C" void run_gpu(const unsigned char *input, int rows, int cols, unsigned char *output);

namespace {

template<typename Function>
double measureMs(Function function, int repeats)
{
    double total = 0.0;
    for(int i = 0; i < repeats; ++i) {
        auto begin = std::chrono::high_resolution_clock::now();
        function();
        auto end = std::chrono::high_resolution_clock::now();
        total += std::chrono::duration<double, std::milli>(end - begin).count();
    }
    return total / repeats;
}

} // namespace

int main(int argc, char **argv)
{
    std::string path = (argc == 2) ? argv[1] : "sample.bmp";
    cv::Mat base = cv::imread(path);
    if(base.empty()) {
        std::printf("cannot load %s\n", path.c_str());
        return -1;
    }

    const cv::Size sizes[] = {
        cv::Size(396, 321),
        cv::Size(1280, 720),
        cv::Size(1920, 1080),
        cv::Size(3840, 2160)
    };
    const int repeats = 3;

    std::printf("%-12s %12s %12s %10s %8s\n", "resolution", "CPU(ms)", "GPU(ms)", "speedup", "MAE");

    for(const cv::Size &size : sizes) {
        cv::Mat image;
        cv::resize(base, image, size);

        cv::Mat cpuOutput;
        SpecularHighlightRemoval remover;
        remover.initialize(image.rows, image.cols);
        cpuOutput = remover.run(image); // warm-up
        double cpuMs = measureMs([&]() { cpuOutput = remover.run(image); }, repeats);

        cv::Mat gpuOutput(image.size(), CV_8UC3);
        run_gpu(image.ptr<unsigned char>(), image.rows, image.cols, gpuOutput.ptr<unsigned char>()); // warm-up
        double gpuMs = measureMs([&]() {
            run_gpu(image.ptr<unsigned char>(), image.rows, image.cols, gpuOutput.ptr<unsigned char>());
        }, repeats);

        cv::Mat diff;
        cv::absdiff(cpuOutput, gpuOutput, diff);
        const double mae = cv::mean(diff)[0];

        std::printf("%4dx%-4d    %12.2f %12.2f %9.2fx %8.2f\n",
                    size.width, size.height, cpuMs, gpuMs, cpuMs / gpuMs, mae);
    }

    return 0;
}
