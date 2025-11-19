# Use the official slim Python image from the Docker Hub
FROM python:3.10.11-slim

WORKDIR /mars24_cds_mushroom

# Copy the requirements.txt file into the image
COPY requirements.txt /mars24_cds_mushroom/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r /mars24_cds_mushroom/requirements.txt

# Install libGL and libglib2.0 libraries
RUN apt-get update && apt-get install -y libgl1-mesa-glx libglib2.0-0

# Copy only the mush_app.py file
COPY src/streamlit/mush_app.py /mars24_cds_mushroom/src/streamlit/mush_app.py

# Command to run the Streamlit app
CMD ["streamlit", "run", "/mars24_cds_mushroom/src/streamlit/mush_app.py"]