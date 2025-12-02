FROM --platform=linux/amd64 public.ecr.aws/lambda/python:3.11

# Update pip first to avoid compatibility issues
RUN pip install --upgrade pip

# Install system dependencies available in Amazon Linux 2
RUN yum update -y && \
    yum install -y \
    curl \
    tar \
    xz \
    gcc \
    gcc-c++ \
    make \
    pkgconfig \
    python3-devel \
    && yum clean all

# Install FFmpeg for video processing
RUN cd /tmp && \
    curl -L https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz -o ffmpeg.tar.xz && \
    tar -xf ffmpeg.tar.xz && \
    cp ffmpeg-*-amd64-static/ffmpeg /usr/local/bin/ && \
    cp ffmpeg-*-amd64-static/ffprobe /usr/local/bin/ && \
    chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe && \
    rm -rf /tmp/ffmpeg*

# Copy requirements first to leverage Docker cache
COPY ./lambda/requirements.txt ${LAMBDA_TASK_ROOT}/

# Install Python dependencies with compatible versions
# Install numpy first as it's required by other packages
RUN pip install numpy==1.24.3 --no-cache-dir

# Install OpenCV headless version (optimized for Lambda)
RUN pip install opencv-python-headless==4.9.0.80 --no-cache-dir

# Install other dependencies
RUN pip install ffmpeg-python==0.2.0 --no-cache-dir
RUN pip install Pillow==10.0.1 --no-cache-dir
RUN pip install boto3==1.34.0 --no-cache-dir
RUN pip install requests --no-cache-dir
RUN pip install python-dotenv --no-cache-dir
RUN pip install openai --no-cache-dir

# Copy the rest of the application
COPY . ${LAMBDA_TASK_ROOT}/

# Set environment variables
ENV PYTHONPATH=${LAMBDA_TASK_ROOT}

# Set the CMD to your handler
CMD ["lambda.handler.handler"]