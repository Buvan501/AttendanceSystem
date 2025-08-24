# Smart Attendance System

A modern face recognition-based attendance system with real-time emotion detection and sleepiness monitoring capabilities.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.0+-green.svg)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-orange.svg)

## 🎯 Features

### Core Functionality
- **Automatic Face Recognition**: LBPH-based face recognition for accurate attendance tracking
- **Real-time Emotion Detection**: Detects 7 emotions (Happy, Sad, Angry, Surprise, Fear, Disgust, Neutral)
- **Sleepiness Monitoring**: Eye Aspect Ratio (EAR) based drowsiness detection
- **Live Camera Feed**: Real-time video processing with face detection overlays
- **Attendance Logging**: Automatic CSV-based attendance records with timestamps

### User Interface
- **Modern Design**: Clean, professional interface with intuitive controls
- **Auto-start Camera**: Camera initializes automatically on application launch
- **Live Dashboard**: Real-time statistics and monitoring information
- **Streamlined Controls**: Essential buttons only (Register, Recognition, View Records)
- **Status Indicators**: Visual feedback for system status and operations

### Data Management
- **User Registration**: Easy user enrollment with automatic face sample collection
- **Attendance Records**: Exportable CSV files with name, date, and time
- **Model Persistence**: Trained recognition models saved automatically
- **Duplicate Prevention**: Smart handling of duplicate attendance entries

## 🚀 Quick Start

### Prerequisites

Make sure you have Python 3.8+ installed on your system.

### Installation

1. **Clone or download the project:**
   ```bash
   git clone <repository-url>
   cd AttendanceSystem
   ```

2. **Install required dependencies:**
   ```bash
   pip install opencv-python opencv-contrib-python
   pip install pillow pandas numpy
   pip install tensorflow  # Optional: for emotion detection
   pip install mediapipe   # Optional: for advanced drowsiness detection
   ```

3. **Run the application:**
   ```bash
   python3 app.py
   ```

## 📋 Usage Guide

### First Time Setup

1. **Launch the Application**
   - Run `python3 app.py`
   - Camera will start automatically
   - Welcome dashboard will be displayed

2. **Register Users**
   - Click "📝 Register New User"
   - Enter name and unique numeric ID
   - System will automatically capture face samples
   - User will be added to the recognition database

3. **Start Recognition**
   - Click "▶ Start Recognition"
   - System will begin monitoring and attendance tracking
   - Recognized faces will be logged automatically

### Daily Operations

1. **Monitoring Dashboard**
   - View live statistics on detected faces
   - Monitor emotion distributions
   - Check for sleepiness alerts
   - Track system status

2. **View Attendance**
   - Click "📊 View Attendance"
   - Export records to CSV format
   - Review historical attendance data

## 🔧 Configuration

### File Structure
```
AttendanceSystem/
├── app.py              # Main application file
├── attendance.csv      # Attendance records (auto-generated)
├── users.pkl          # User database (auto-generated)
├── trained_lbph_model.yml  # Trained recognition model
├── requirements.txt    # Dependencies list
└── README.md          # This file
```

### Key Parameters

You can modify these parameters in `app.py`:

- `SAMPLE_COUNT = 18`: Number of face samples per user registration
- `FACE_SIZE = (200, 200)`: Face image dimensions for training
- `BUFFER_LEN = 10`: Recognition buffer size for stability
- `CONFIRM_THRESHOLD = 6`: Minimum confirmations for recognition
- `EAR_THRESHOLD = 0.23`: Eye aspect ratio threshold for sleepiness
- `EAR_CONSEC_FRAMES = 12`: Consecutive frames for sleepiness detection

## 🛠️ Technical Details

### Architecture

- **GUI Framework**: Tkinter with modern styling
- **Computer Vision**: OpenCV for image processing
- **Face Recognition**: LBPH (Local Binary Pattern Histogram)
- **Emotion Detection**: TensorFlow/Keras models (optional)
- **Drowsiness Detection**: MediaPipe Face Mesh + EAR calculation
- **Data Storage**: Pickle files for user data, CSV for attendance

### Recognition Pipeline

1. **Face Detection**: OpenCV Haar Cascades
2. **Face Tracking**: Simple centroid-based tracking
3. **Recognition Buffer**: Rolling buffer for stable predictions
4. **Attendance Logging**: Duplicate prevention with date-based filtering

### Performance Optimization

- **Frame Rate**: 30 FPS video processing
- **Memory Management**: Automatic cleanup of stale trackers
- **Prediction Stability**: Buffer-based confirmation system
- **Resource Usage**: Efficient camera handling and cleanup

## 🔍 Troubleshooting

### Common Issues

1. **Camera Not Working**
   - Check if camera is connected and not used by other applications
   - Try changing camera index in `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

2. **Recognition Accuracy Issues**
   - Ensure good lighting conditions
   - Register users with various angles and expressions
   - Increase `SAMPLE_COUNT` for more training data

3. **Missing Dependencies**
   ```bash
   pip install opencv-contrib-python  # For LBPH recognizer
   pip install pillow                 # For image handling
   pip install pandas                 # For CSV operations
   ```

4. **Performance Issues**
   - Reduce camera resolution in `cv2.VideoCapture` settings
   - Increase `BUFFER_LEN` for more stable but slower recognition
   - Close other applications using camera/CPU resources

### Error Messages

- **"LBPHFaceRecognizer not found"**: Install `opencv-contrib-python`
- **"Camera Error"**: Check camera permissions and availability
- **"TensorFlow missing"**: Install TensorFlow for emotion detection
- **"MediaPipe missing"**: Install MediaPipe for advanced drowsiness detection

## 📊 Features in Detail

### Face Recognition
- Uses LBPH algorithm for robust face recognition
- Handles varying lighting conditions
- Supports multiple face detection simultaneously
- Buffer-based confirmation system reduces false positives

### Emotion Detection (Optional)
- Supports TensorFlow/Keras models
- Real-time emotion classification
- Dashboard statistics for emotion monitoring
- Configurable emotion model loading

### Sleepiness Detection (Optional)
- Eye Aspect Ratio (EAR) calculation
- MediaPipe Face Mesh integration
- Consecutive frame threshold for accuracy
- Real-time drowsiness alerts

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- OpenCV community for computer vision tools
- MediaPipe team for face mesh solutions
- TensorFlow team for machine learning framework
- Python Tkinter for GUI capabilities

## 📞 Support

If you encounter any issues or have questions:

1. Check the troubleshooting section above
2. Review the error messages and solutions
3. Open an issue in the repository
4. Contact the development team

---

**Made with ❤️ for efficient attendance management**
