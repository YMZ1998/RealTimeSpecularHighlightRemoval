#include <opencv2/opencv.hpp>
#include "SpecularHighlightRemoval/SpecularHighlightRemoval.h"
#include "SpecularHighlightRemoval/HighlightRefinement.h"

#include <cstdio>
#include <string>

namespace {

std::string resolveImagePath(int argc, char **argv)
{
    if(argc == 2)
        return argv[1];

    std::string exePath = argv[0];
    std::string::size_type slash = exePath.find_last_of("\\/");
    if(slash != std::string::npos)
        return exePath.substr(0, slash) + "/sample.bmp";
    return "sample.bmp";
}

} // namespace

int main(int argc, char **argv)
{
    if(argc != 2)
        std::printf("Usage: SpecularHighlightRemoval.exe [imagefile.extension]\n");

    std::string imagePath = resolveImagePath(argc, argv);
    cv::Mat inputImage = cv::imread(imagePath);
    if(inputImage.empty())
    {
        std::printf("Failed to load image: %s\n", imagePath.c_str());
        std::printf("Press Enter to exit...\n");
        std::getchar();
        return -1;
    }

    SpecularHighlightRemoval remover;
    HighlightRefinement refinement;

    remover.initialize(inputImage.rows, inputImage.cols);
    cv::Mat diffuseImage = remover.run(inputImage);
    cv::Mat outputImage = refinement.apply(diffuseImage, remover.getSpecularImage());

    std::printf("Press Enter in the image window to exit...\n");
    while(cv::waitKey(33) != 13)
    {
        cv::imshow("Input Image", inputImage);
        cv::imshow("Output Image", outputImage);
    }

    return 0;
}
