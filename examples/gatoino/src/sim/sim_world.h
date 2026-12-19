#ifndef GATOINO_SIM_SIM_WORLD_H_
#define GATOINO_SIM_SIM_WORLD_H_

#include <mutex>
#include <random>

#include <opencv2/core.hpp>

#include "app/ports.h"
#include "vision/yolov5_post_process.h"

/*
 * A simulated living room for running Gatoino on a PC.
 *
 * It is both the camera (FrameSource) and the rig (Actuators): servo angles
 * slew toward the commanded angles, the laser dot is drawn where they point,
 * and a cartoon cat wanders, chases the dot when it is close, pounces, and
 * gets bored. A person can be toggled in. Ground truth for
 * the fake detector is read with truth().
 */
struct SimTruth {
    bool cat_visible;
    cv::Rect2f cat;
    bool person_visible;
    cv::Rect2f person;
};

struct SimStats {
    unsigned long frames;
    unsigned long laser_on_frames;
    unsigned long laser_near_cat_frames;  // dot within 1.5 cat widths of the cat
    unsigned long laser_on_cat_frames;    // dot lit on the cat's box (should stay near 0)
    unsigned long laser_on_person_frames; // dot lit on the person's box (should stay 0)
    unsigned long chase_frames;           // cat actively chasing the dot
    unsigned long pounces;
    unsigned long catches;                // cat got its paws on the dot
    unsigned long servo_moves_no_camera;  // steps the servos moved while the camera was off
    unsigned long laser_on_no_camera;     // steps the laser was on while the camera was off (should stay 0)
};

enum SimCatMode {
    SIM_CAT_WANDER = 0,
    SIM_CAT_CHASE = 1,
    SIM_CAT_POUNCE = 2,
    SIM_CAT_REST = 3,
    SIM_CAT_PIN = 4,     // paws on the dot for a moment, then it escapes
};

class SimWorld : public FrameSource, public Actuators {
public:
    SimWorld(int width, int height, unsigned int seed);
    ~SimWorld() override;

    // FrameSource: advances the simulation by the real time since the last
    // call and renders a frame. Returns false while a camera stall is simulated.
    bool read(cv::Mat &frame) override;

    // Actuators.
    int set_angles(float pan_deg, float tilt_deg) override;
    int set_rails(bool powered) override;
    int set_laser(bool on) override;

    SimTruth truth();
    SimStats stats();
    const char *cat_mode_name();

    // Interactive controls (desktop keys / mouse, or a headless script).
    void set_cat_visible(bool visible);
    void set_person_visible(bool visible);
    void set_camera_stalled(bool stalled);
    // A rig built wrong, for trying Hardware check > Calibrate aim: servos
    // turning the other way, or plugged into each other's sockets.
    void set_miswired(bool reverse_pan, bool reverse_tilt, bool swap);
    // A camera mounted turned (a CameraFlip): its pictures come out that way.
    void set_camera_turned(int flip);
    void drag_cat_to(float x, float y);
    void release_cat();
    bool cat_visible();
    bool person_visible();
    bool camera_stalled();

    // Where the dot would land for the current servo angles (frame pixels).
    cv::Point2f laser_point();

private:
    void step(double dt);
    void step_cat(double dt, bool dot_visible, const cv::Point2f &dot);
    void render(cv::Mat &frame);
    float uniform(float lo, float hi);

    int width_;
    int height_;
    std::mutex mutex_;
    std::mt19937 rng_;
    cv::Mat background_;
    double last_step_sec_;
    double sim_time_sec_;

    // Rig.
    float cmd_pan_deg_, cmd_tilt_deg_;
    float pan_deg_, tilt_deg_;
    bool rails_powered_;
    bool laser_on_;

    // Cat.
    bool cat_visible_;
    bool cat_dragged_;
    cv::Point2f cat_pos_;
    cv::Point2f cat_vel_;
    cv::Point2f cat_waypoint_;
    SimCatMode cat_mode_;
    double cat_mode_until_sec_;
    double cat_interest_sec_;  // how much longer the cat will keep chasing
    bool cat_pin_armed_;       // the dot got away since the last catch
    cv::Point2f pounce_goal_;  // a pounce is a committed leap: the cat aims once and overshoots

    // Person.
    bool person_visible_;

    bool camera_stalled_;
    int camera_turned_;
    bool miswire_reverse_pan_;
    bool miswire_reverse_tilt_;
    bool miswire_swap_;
    SimStats stats_;
};

// DetectorFn backed by SimWorld ground truth, with jitter, occasional misses
// and NPU-like latency. user is a SimWorld*.
int sim_detect(void *user,
               const cv::Mat &frame,
               Yolov5CatTrackInfo *track,
               Yolov5SceneDetections *scene);

#endif
