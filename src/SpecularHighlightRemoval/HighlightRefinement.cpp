#include "SpecularHighlightRemoval/HighlightRefinement.h"

HighlightRefinement::HighlightRefinement(int threshold, int inpaintRadius)
    : threshold_(threshold), radius_(inpaintRadius)
{
}

cv::Mat HighlightRefinement::apply(const cv::Mat &diffuseImage, const cv::Mat &specularImage) const
{
    if(diffuseImage.empty() || specularImage.empty() || diffuseImage.size() != specularImage.size())
        return diffuseImage.clone();

    cv::Mat specularGray;
    cv::cvtColor(specularImage, specularGray, cv::COLOR_BGR2GRAY);

    cv::Mat highlightMask;
    cv::threshold(specularGray, highlightMask, threshold_, 255, cv::THRESH_BINARY);

    cv::Mat refinedImage;
    cv::inpaint(diffuseImage, highlightMask, refinedImage, radius_, cv::INPAINT_TELEA);
    return refinedImage;
}
