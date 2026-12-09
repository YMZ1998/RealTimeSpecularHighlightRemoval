#ifndef HIGHLIGHT_REFINEMENT_H
#define HIGHLIGHT_REFINEMENT_H

#include <opencv2/opencv.hpp>

// Post-processing for highlight removal: build a mask from the separated
// specular component and inpaint the residual dark spots with surrounding
// colors so that the cleaned area looks natural.
class HighlightRefinement
{
public:
    explicit HighlightRefinement(int threshold = 80, int inpaintRadius = 3);

    void setThreshold(int threshold) { threshold_ = threshold; }
    void setInpaintRadius(int radius) { radius_ = radius; }

    int threshold() const { return threshold_; }
    int inpaintRadius() const { return radius_; }

    cv::Mat apply(const cv::Mat &diffuseImage, const cv::Mat &specularImage) const;

private:
    int threshold_;
    int radius_;
};

#endif
