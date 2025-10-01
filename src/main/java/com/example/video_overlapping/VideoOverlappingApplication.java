package com.example.video_overlapping;

import org.opencv.calib3d.Calib3d;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.DMatch;
import org.opencv.core.KeyPoint;
import org.opencv.core.Mat;
import org.opencv.core.MatOfDMatch;
import org.opencv.core.MatOfKeyPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Size;
import org.opencv.features2d.DescriptorMatcher;
import org.opencv.features2d.ORB;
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
    private final AtomicReference<Mat> blendedRef = new AtomicReference<>(new Mat());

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

            try {
                camera1 = getCamera(1);
                Thread.sleep(4000);
                camera2 = getCamera(2);
                Thread.sleep(2000);
            } catch (Exception e) {
                System.out.println("Error initializing cameras: " + e.getMessage());
            }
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
            int ok = 0, fail = 0;
            while (camera1.isOpened()) {
                if (camera1.read(local)) {
                    frame1Ref.set(local.clone());
                    ok++;
                } else {
                    fail++;
                    if (fail % 50 == 0) System.out.println("[cam1] read fail x" + fail);
                }
                if (ok == 1) System.out.println("[cam1] first frame: " + local.size());
                sleepQuiet(5);
            }
        });

        Thread.startVirtualThread(() -> {
            Mat local = new Mat();
            int ok = 0, fail = 0;
            while (camera2.isOpened()) {
                if (camera2.read(local)) {
                    frame2Ref.set(local.clone());
                    ok++;
                } else {
                    fail++;
                    if (fail % 50 == 0) System.out.println("[cam2] read fail x" + fail);
                }
                if (ok == 1) System.out.println("[cam2] first frame: " + local.size());
                sleepQuiet(5);
            }
        });
    }

    private void startProcessor() {
        Thread.startVirtualThread(() -> {
            while (true) {
                Mat f1 = frame1Ref.get();
                Mat f2 = frame2Ref.get();
                if (f1.empty() || f2.empty()) { sleepQuiet(10); continue; }

                // фолбек: одразу щось показуємо
                if (homography == null) {
                    blendedRef.set(f1);
                    Mat H = estimateHomographyORB(f1, f2);
                    if (H != null) {
                        homography = H;
                        System.out.println("Homography estimated.");
                    } else {
                        System.out.println("[WARN] No homography yet (not enough matches).");
                        sleepQuiet(50);
                    }
                    continue;
                }

                Mat warped2 = new Mat();
                Imgproc.warpPerspective(f2, warped2, homography, f1.size());
                Mat blended = new Mat();
                Core.addWeighted(f1, 0.5, warped2, 0.5, 0, blended);
                blendedRef.set(blended);
            }
        });
    }

    private void displayLoop() {
        HighGui.namedWindow("Blended", HighGui.WINDOW_NORMAL);
        HighGui.resizeWindow("Blended", 1280, 720);

        Mat black = Mat.zeros(new Size(640, 480), CvType.CV_8UC3);
        HighGui.imshow("Blended", black);
        HighGui.waitKey(1); // перший раз після першого imshow — обов'язково

        while (true) {
            Mat img = blendedRef.get();
            HighGui.imshow("Blended", img.empty() ? black : img);

            int key = HighGui.waitKey(1);
            if (key == 27) break;
            sleepQuiet(5);
        }
        cleanup();
    }

    private Mat estimateHomographyORB(Mat imgA, Mat imgB) {
        // краще в сірому + equalize для кімнатного світла
        Mat a = new Mat(), b = new Mat();
        Imgproc.cvtColor(imgA, a, Imgproc.COLOR_BGR2GRAY);
        Imgproc.cvtColor(imgB, b, Imgproc.COLOR_BGR2GRAY);
        Imgproc.equalizeHist(a, a);
        Imgproc.equalizeHist(b, b);

        MatOfKeyPoint kpA = new MatOfKeyPoint(), kpB = new MatOfKeyPoint();
        Mat descA = new Mat(), descB = new Mat();
        orb.detectAndCompute(a, new Mat(), kpA, descA);
        orb.detectAndCompute(b, new Mat(), kpB, descB);

        if (descA.empty() || descB.empty()) {
            System.out.printf("ORB: kpA=%d kpB=%d (empty desc)%n",
                    (int)kpA.size().height, (int)kpB.size().height);
            return null;
        }

        List<MatOfDMatch> knn = new ArrayList<>();
        matcher.knnMatch(descA, descB, knn, 2);

        List<DMatch> good = new ArrayList<>();
        final float ratio = 0.8f; // трохи м’якше, щоб зловити більше матчів
        for (MatOfDMatch m : knn) {
            DMatch[] p = m.toArray();
            if (p.length == 2 && p[0].distance < ratio * p[1].distance) good.add(p[0]);
        }
        System.out.printf("ORB: kpA=%d kpB=%d knn=%d good=%d%n",
                (int)kpA.size().height, (int)kpB.size().height, knn.size(), good.size());

        if (good.size() < 12) return null;

        List<Point> ptsA = new ArrayList<>(), ptsB = new ArrayList<>();
        KeyPoint[] aKP = kpA.toArray(), bKP = kpB.toArray();
        for (DMatch d : good) {
            ptsA.add(aKP[d.queryIdx].pt);
            ptsB.add(bKP[d.trainIdx].pt);
        }
        MatOfPoint2f src = new MatOfPoint2f();  // B
        MatOfPoint2f dst = new MatOfPoint2f();  // A
        src.fromList(ptsB);
        dst.fromList(ptsA);

        Mat mask = new Mat();
        Mat H = Calib3d.findHomography(src, dst, Calib3d.RANSAC, 3.0, mask);
        if (H == null || H.empty()) return null;
        if (Core.countNonZero(mask) < 0.5 * good.size()) return null;
        return H;
    }

    private VideoCapture getCamera(int index) {
        VideoCapture camera = new VideoCapture(index, Videoio.CAP_DSHOW); // <-- важливо на Windows
        if (!camera.isOpened()) {
            System.out.println("Error: Camera " + index + " is not available.");
            return null;
        }

        // MJPG часто потрібний, щоб отримати 1080p@30
        camera.set(Videoio.CAP_PROP_FOURCC, VideoWriter.fourcc('M','J','P','G'));
        camera.set(Videoio.CAP_PROP_FRAME_WIDTH, 1920);
        camera.set(Videoio.CAP_PROP_FRAME_HEIGHT, 1080);
        camera.set(Videoio.CAP_PROP_FPS, 30);

        // Лог для перевірки реальних параметрів, які дав драйвер:
        System.out.printf("[cam%d] opened: %.0fx%.0f @ %.0f fps (fourcc=%.0f)%n",
                index,
                camera.get(Videoio.CAP_PROP_FRAME_WIDTH),
                camera.get(Videoio.CAP_PROP_FRAME_HEIGHT),
                camera.get(Videoio.CAP_PROP_FPS),
                camera.get(Videoio.CAP_PROP_FOURCC));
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
        } catch (Exception ignored) {
        }
    }

    private static void sleepQuiet(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException ignored) {
        }
    }
}
