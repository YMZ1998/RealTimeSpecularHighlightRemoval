#include <opencv2/opencv.hpp>
#include "SpecularHighlightRemoval/SpecularHighlightRemoval.h"
#include <string>

static void save(const cv::Mat &img, const std::string &name)
{
    cv::imwrite(name, img);
    printf("saved %s\n", name.c_str());
}

int main(int argc, char **argv)
{
    std::string path = (argc == 2) ? argv[1] : "sample.bmp";
    cv::Mat image = cv::imread(path);
    if(image.empty()) {
        printf("cannot load %s\n", path.c_str());
        return -1;
    }

    const float strengths[] = {1.0f, 1.3f, 1.6f, 2.0f, 2.5f};
    for(float k : strengths) {
        SpecularHighlightRemoval s;
        s.setStrength(k);
        s.initialize(image.rows, image.cols);
        cv::Mat out = s.run(image);
        char name[64];
        sprintf_s(name, "tune_k%03d.bmp", (int)(k * 100));
        save(out, name);
    }

    {
        SpecularHighlightRemoval s;
        s.initialize(image.rows, image.cols);
        cv::Mat out = s.run(image);
        cv::Mat gray;
        cv::cvtColor(s.getSpecularImage(), gray, cv::COLOR_BGR2GRAY);
        const int thresholds[] = {50, 80, 110};
        for(int th : thresholds) {
            cv::Mat mask;
            cv::threshold(gray, mask, th, 255, cv::THRESH_BINARY);
            cv::Mat inpainted;
            cv::inpaint(out, mask, inpainted, 3, cv::INPAINT_TELEA);
            char name[64];
            sprintf_s(name, "tune_inpaint_%03d.bmp", th);
            save(inpainted, name);
        }
    }

    {
        SpecularHighlightRemoval s;
        s.disableSort();
        s.setNumberOfIterations(10);
        s.setThreshold(0.6f);
        s.setStepValue(0.05f);
        s.initialize(image.rows, image.cols);
        cv::Mat out = s.run(image);
        save(out, "tune_nosort.bmp");
    }

    return 0;
}
