#include <opencv2/opencv.hpp>
#include "SpecularHighlightRemoval/SpecularHighlightRemoval.h"
#include "SpecularHighlightRemoval/HighlightRefinement.h"

#include <cstdio>
#include <string>

namespace {

void saveImage(const cv::Mat &image, const std::string &name)
{
    cv::imwrite(name, image);
    std::printf("saved %s\n", name.c_str());
}

std::string makeName(const char *prefix, int value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%s%03d.bmp", prefix, value);
    return buffer;
}

} // namespace

int main(int argc, char **argv)
{
    std::string path = (argc == 2) ? argv[1] : "sample.bmp";
    cv::Mat image = cv::imread(path);
    if(image.empty())
    {
        std::printf("cannot load %s\n", path.c_str());
        return -1;
    }

    const float strengths[] = {1.0f, 1.3f, 1.6f, 2.0f, 2.5f};
    for(float strength : strengths)
    {
        SpecularHighlightRemoval remover;
        remover.setStrength(strength);
        remover.initialize(image.rows, image.cols);
        saveImage(remover.run(image), makeName("tune_k", static_cast<int>(strength * 100)));
    }

    {
        SpecularHighlightRemoval remover;
        remover.initialize(image.rows, image.cols);
        cv::Mat diffuseImage = remover.run(image);

        const int thresholds[] = {50, 80, 110};
        for(int threshold : thresholds)
        {
            HighlightRefinement refinement(threshold);
            saveImage(refinement.apply(diffuseImage, remover.getSpecularImage()),
                      makeName("tune_inpaint_", threshold));
        }
    }

    {
        SpecularHighlightRemoval remover;
        remover.disableSort();
        remover.setNumberOfIterations(10);
        remover.setThreshold(0.6f);
        remover.setStepValue(0.05f);
        remover.initialize(image.rows, image.cols);
        saveImage(remover.run(image), "tune_nosort.bmp");
    }

    return 0;
}
