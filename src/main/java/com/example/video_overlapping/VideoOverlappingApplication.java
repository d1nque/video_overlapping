package com.example.video_overlapping;

import org.opencv.calib3d.Calib3d;
import org.opencv.core.*;
import org.opencv.features2d.*;
import org.opencv.highgui.HighGui;
import org.opencv.imgproc.Imgproc;
import org.opencv.videoio.VideoCapture;
import org.opencv.videoio.VideoWriter;
import org.opencv.videoio.Videoio;
import org.springframework.boot.CommandLineRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.ApplicationContext;
import org.springframework.context.annotation.Bean;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

@SpringBootApplication
public class VideoOverlappingApplication {

    private VideoCapture camera1;
    private VideoCapture camera2;

    // Поточні кадри (потокобезпечно через AtomicReference)
    private final AtomicReference<Mat> frame1Ref = new AtomicReference<>(new Mat());
    private final AtomicReference<Mat> frame2Ref = new AtomicReference<>(new Mat());

    private volatile Mat homography;

    private final DescriptorMatcher matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING);
    private final ORB orb = ORB.create(1200, 1.2f, 8, 31, 0, 2, ORB.HARRIS_SCORE, 31, 20);

    public static void main(String[] args) {
        System.setProperty("java.awt.headless", "false");
        nu.pattern.OpenCV.loadLocally();
        SpringApplication.run(VideoOverlappingApplication.class, args);
    }

    @Bean
    public CommandLineRunner commandLineRunner(ApplicationContext ctx) {
        return args -> {
            camera1 = getCamera(2);
            camera2 = getCamera(4);
            if (camera1 == null || camera2 == null) {
                System.out.println("Camera is not initialized.");
                return;
            }

            Runtime.getRuntime().addShutdownHook(new Thread(this::cleanup));

            startReaders();     // читання кадрів у віртуальних тредах (ок)
            startProcessor();   // оцінка H та побудова blended у віртуальному треді

            // 2) NON-daemon тред з HighGui (imshow + waitKey), тримає JVM живою
            Thread viewer = new Thread(this::displayLoop, "viewer-thread");
            viewer.setDaemon(false);
            viewer.start();

            // Або альтернативно: new CountDownLatch(1).await();
        };
    }

    private void startReaders() {
        Thread.startVirtualThread(() -> {
            Mat local = new Mat();
            while (camera1.isOpened()) {
                if (camera1.read(local)) frame1Ref.set(local.clone());
                try { Thread.sleep(5); } catch (InterruptedException ignored) {}
            }
        });

        Thread.startVirtualThread(() -> {
            Mat local = new Mat();
            while (camera2.isOpened()) {
                if (camera2.read(local)) frame2Ref.set(local.clone());
                try { Thread.sleep(5); } catch (InterruptedException ignored) {}
            }
        });
    }

    private void startProcessor() {
        Thread.startVirtualThread(() -> {
            while (true) {
                Mat f1 = frame1Ref.get();
                Mat f2 = frame2Ref.get();
                if (f1.empty() || f2.empty()) {
                    sleepQuiet(10);
                    continue;
                }

                // Калібровка (якщо ще не зроблено)
                if (homography == null) {
                    Mat H = estimateHomographyORB(f1, f2);
                    if (H != null) {
                        homography = H;
                        System.out.println("Homography estimated.");
                    } else {
                        sleepQuiet(50);
                        continue;
                    }
                }

                // Трансформація другого кадру
                Mat warped2 = new Mat();
                Imgproc.warpPerspective(f2, warped2, homography, f1.size());

                // Напівпрозоре накладання
                Mat blended = new Mat();
                Core.addWeighted(f1, 0.5, warped2, 0.5, 0, blended);

                // --- ВИВІД НА ЕКРАН ---
                HighGui.imshow("Camera1", f1);
                HighGui.imshow("Camera2 warped -> Camera1", warped2);
                HighGui.imshow("Blended", blended);

                // Важливо: щоб оновлювались вікна
                int key = HighGui.waitKey(1);
                if (key == 27) { // ESC
                    break;
                }
            }
        });
    }

    private void displayLoop() {
        HighGui.namedWindow("Blended", HighGui.WINDOW_NORMAL);
        HighGui.resizeWindow("Blended", 1280, 720);

        while (true) {
            Mat img = frame1Ref.get();
            if (!img.empty()) {
                HighGui.imshow("Blended", img);
            }
            int key = HighGui.waitKey(1);
            if (key == 27) break; // ESC щоб вийти
        }
        cleanup();
    }

    private Mat estimateHomographyORB(Mat imgA, Mat imgB) {
        MatOfKeyPoint kpA = new MatOfKeyPoint(), kpB = new MatOfKeyPoint();
        Mat descA = new Mat(), descB = new Mat();
        orb.detectAndCompute(imgA, new Mat(), kpA, descA);
        orb.detectAndCompute(imgB, new Mat(), kpB, descB);
        if (descA.empty() || descB.empty()) return null;

        List<MatOfDMatch> knn = new ArrayList<>();
        matcher.knnMatch(descA, descB, knn, 2);

        List<DMatch> good = new ArrayList<>();
        final float ratio = 0.75f;
        for (MatOfDMatch m : knn) {
            DMatch[] p = m.toArray();
            if (p.length == 2 && p[0].distance < ratio * p[1].distance) good.add(p[0]);
        }
        good.sort(Comparator.comparingDouble(d -> d.distance));
        if (good.size() < 12) return null;

        List<Point> ptsA = new ArrayList<>(), ptsB = new ArrayList<>();
        KeyPoint[] a = kpA.toArray(), b = kpB.toArray();
        for (DMatch d : good) {
            ptsA.add(a[d.queryIdx].pt);
            ptsB.add(b[d.trainIdx].pt);
        }
        MatOfPoint2f src = new MatOfPoint2f();  // imgB
        MatOfPoint2f dst = new MatOfPoint2f();  // imgA
        src.fromList(ptsB);
        dst.fromList(ptsA);

        Mat mask = new Mat();
        Mat H = Calib3d.findHomography(src, dst, Calib3d.RANSAC, 3.0, mask);
        if (H == null || H.empty()) return null;
        if (Core.countNonZero(mask) < 0.5 * good.size()) return null;
        return H;
    }

    private VideoCapture getCamera(int index) {
        VideoCapture camera = new VideoCapture(index);
        if (!camera.isOpened()) {
            System.out.println("Error: Camera " + index + " is not available.");
            return null;
        }
        setVideoCaptureProperties(camera);
        return camera;
    }

    private void setVideoCaptureProperties(VideoCapture camera) {
        camera.set(Videoio.CAP_PROP_FOURCC, VideoWriter.fourcc('M', 'J', 'P', 'G'));
        camera.set(Videoio.CAP_PROP_FRAME_WIDTH, 1920);
        camera.set(Videoio.CAP_PROP_FRAME_HEIGHT, 1080);
        camera.set(Videoio.CAP_PROP_FPS, 30);
    }

    private void cleanup() {
        try {
            if (camera1 != null && camera1.isOpened()) camera1.release();
            if (camera2 != null && camera2.isOpened()) camera2.release();
        } catch (Exception ignored) {}
    }

    private static void sleepQuiet(long ms) {
        try { Thread.sleep(ms); } catch (InterruptedException ignored) {}
    }
}
