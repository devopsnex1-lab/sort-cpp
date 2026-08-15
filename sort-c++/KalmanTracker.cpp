///////////////////////////////////////////////////////////////////////////////
// KalmanTracker.cpp: KalmanTracker Class Implementation Declaration

#include "KalmanTracker.h"
#include <iostream>

int KalmanTracker::kf_count = 0;

// initialize Kalman filter
void KalmanTracker::init_kf(StateType stateMat)
{
    int stateNum = 7;
    int measureNum = 4;
    kf = cv::KalmanFilter(stateNum, measureNum, 0);

    measurement = cv::Mat::zeros(measureNum, 1, CV_32F);

    // Ініціалізація матриці переходу без використання застарілого <<
    cv::Mat transition = cv::Mat::eye(stateNum, stateNum, CV_32F);
    transition.at<float>(0, 4) = 1;
    transition.at<float>(1, 5) = 1;
    transition.at<float>(2, 6) = 1;
    kf.transitionMatrix = transition;

    cv::setIdentity(kf.measurementMatrix);
    cv::setIdentity(kf.processNoiseCov, cv::Scalar::all(1e-2));
    cv::setIdentity(kf.measurementNoiseCov, cv::Scalar::all(1e-1));
    cv::setIdentity(kf.errorCovPost, cv::Scalar::all(1));

    // initialize state vector with bounding box in [cx,cy,s,r] style
    kf.statePost.at<float>(0, 0) = stateMat.x + stateMat.width / 2;
    kf.statePost.at<float>(1, 0) = stateMat.y + stateMat.height / 2;
    kf.statePost.at<float>(2, 0) = stateMat.area();
    kf.statePost.at<float>(3, 0) = stateMat.width / stateMat.height;
}

// Predict the estimated bounding box.
StateType KalmanTracker::predict()
{
    cv::Mat p = kf.predict();
    m_age += 1;

    if (m_time_since_update > 0)
        m_hit_streak = 0;
    m_time_since_update += 1;

    StateType predictBox = get_rect_xysr(p.at<float>(0, 0), p.at<float>(1, 0),
                                         p.at<float>(2, 0), p.at<float>(3, 0));

    m_history.push_back(predictBox);
    return m_history.back();
}

// Update the state vector with observed bounding box.
void KalmanTracker::update(StateType stateMat)
{
    m_time_since_update = 0;
    m_history.clear();
    m_hits += 1;
    m_hit_streak += 1;

    measurement.at<float>(0, 0) = stateMat.x + stateMat.width / 2;
    measurement.at<float>(1, 0) = stateMat.y + stateMat.height / 2;
    measurement.at<float>(2, 0) = stateMat.area();
    measurement.at<float>(3, 0) = stateMat.width / stateMat.height;

    kf.correct(measurement);
}

// Return the current state vector
StateType KalmanTracker::get_state()
{
    cv::Mat s = kf.statePost;
    return get_rect_xysr(s.at<float>(0, 0), s.at<float>(1, 0),
                         s.at<float>(2, 0), s.at<float>(3, 0));
}

// Convert bounding box from [cx,cy,s,r] to [x,y,w,h] style.
StateType KalmanTracker::get_rect_xysr(float cx, float cy, float s, float r)
{
    float sr = s * r;
    if (sr < 0.0f) sr = 0.0f;

    float w = sqrt(sr);
    if (w == 0.0f) w = 1e-6f;

    float h = s / w;
    float x = (cx - w / 2);
    float y = (cy - h / 2);

    if (x < 0 && cx > 0) x = 0;
    if (y < 0 && cy > 0) y = 0;

    return StateType(x, y, w, h);
}

// --------------------------------------------------------------------
// Тестова функція для перевірки KalmanTracker
// --------------------------------------------------------------------
void TestKF()
{
    std::cout << "--- Run KalmanTracker Test ---" << std::endl;

    // Створюємо початковий Bounding Box [x, y, width, height]
    StateType initRect(100.0f, 100.0f, 50.0f, 50.0f);
    KalmanTracker tracker(initRect);

    std::cout << "Initial state: x=" << initRect.x << ", y=" << initRect.y 
              << ", w=" << initRect.width << ", h=" << initRect.height << std::endl;

    // Симуляція кількох кадрів руху об'єкта
    for (int i = 1; i <= 5; ++i)
    {
        // 1. Прогноз
        StateType predicted = tracker.predict();
        
        // 2. Симуляція вимірювання (об'єкт рухається по діагоналі)
        StateType detected(100.0f + i * 5.0f, 100.0f + i * 5.0f, 50.0f, 50.0f);
        tracker.update(detected);

        // 3. Отримання поточного уточненого стану
        StateType current = tracker.get_state();

        std::cout << "Frame " << i << " | Predicted: [" << predicted.x << ", " << predicted.y 
                  << "] | Corrected: [" << current.x << ", " << current.y << "]" << std::endl;
    }

    std::cout << "Test completed successfully!" << std::endl;
}

// Entry point
int main()
{
    TestKF();
    return 0;
}