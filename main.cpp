#include <opencv2\opencv.hpp>
#include "SpecularHighlightRemoval\SpecularHighlightRemoval.h"
#include <stdio.h>
#include <string>

int main(int argc, char **argv) 
{

	if(argc != 2) 
	{
		printf("Usage: SpecularHighlightRemoval.exe [imagefile.extension]\n");
		printf("No image argument supplied, using sample.bmp.\n");
	}
	std::string imagePath = "sample.bmp";
	if(argc == 2) {
		imagePath = argv[1];
	} else {
		std::string exePath = argv[0];
		size_t slash = exePath.find_last_of("\\/");
		if(slash != std::string::npos)
			imagePath = exePath.substr(0, slash) + "\\sample.bmp";
	}

	cv::Mat inputImage = cv::imread(imagePath);
	if(inputImage.empty()) 
	{
		printf("Failed to load image: %s\n", imagePath.c_str());
		printf("Press Enter to exit...\n");
		getchar();
		return -1;
	}
	cv::Mat outputImage;

	SpecularHighlightRemoval specularHighlightRemoval;
	specularHighlightRemoval.initialize(inputImage.rows, inputImage.cols);
	outputImage = specularHighlightRemoval.run(inputImage);
	cv::Mat specularGray;
	cv::cvtColor(specularHighlightRemoval.getSpecularImage(), specularGray, cv::COLOR_BGR2GRAY);
	cv::Mat highlightMask;
	cv::threshold(specularGray, highlightMask, 80, 255, cv::THRESH_BINARY);
	cv::inpaint(outputImage, highlightMask, outputImage, 3, cv::INPAINT_TELEA);

	printf("Press Enter in the image window to exit...\n");
	while(cv::waitKey(33) != 13) 
	{
		cv::imshow("Input Image", inputImage);
		cv::imshow("Output Image", outputImage);
	}

	return 0;
	
}
