# smart_classroom_hub_updated.py
# SmartClassroom Hub - Streamlit MVP (LBPH-based face matching)
# Single-file Streamlit app implementing:
# - Student Performance Predictor (train on CSV of student features)
# - Assignment Feedback Sentiment Analysis (CSV or paste)
# - Face-based Attendance (detection + LBPH matching using opencv-contrib)
# - Dashboard visualizations, exports (CSV + simple PDF)
#
# Dependencies:
# pip install streamlit pandas numpy scikit-learn matplotlib plotly wordcloud opencv-contrib-python pillow
# Optional (sentiment & PDF): pip install textblob fpdf
# If textblob is used, also run: python -m textblob.download_corpora

import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
import base64
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import plotly.express as px
import cv2
from PIL import Image
import os
import tempfile
import math
import traceback

# Optional imports
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except Exception:
    TEXTBLOB_AVAILABLE = False

try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except Exception:
    FPDF_AVAILABLE = False

# Try to access LBPH (opencv-contrib)
LBPH_AVAILABLE = True
try:
    # Access the face module (may not exist in plain opencv-python)
    recognizer_test = cv2.face.LBPHFaceRecognizer_create()
except Exception:
    LBPH_AVAILABLE = False

st.set_page_config(page_title='SmartClassroom Hub', layout='wide')
st.title('SmartClassroom Hub ')

st.markdown("""
Upload classroom data, run simple ML models, match faces with LBPH (OpenCV), and export reports.

""")

# ---------------------
# Helpers
# ---------------------
def get_table_download_link(df, filename='data.csv'):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f"data:file/csv;base64,{b64}"
    return href

def create_pdf_summary(class_name, summary_text, out_path):
    if not FPDF_AVAILABLE:
        raise RuntimeError('FPDF not installed')
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, f'SmartClassroom Report - {class_name}', ln=True)
    pdf.set_font('Arial', '', 12)
    for line in summary_text.split('\n'):
        pdf.multi_cell(0, 8, line)
    pdf.output(out_path)
    return out_path

def pil_to_cv2(img_pil):
    """Convert PIL Image to OpenCV RGB ndarray."""
    arr = np.array(img_pil)
    # PIL -> RGB; OpenCV often uses BGR but we will consistently use RGB for processing from PIL
    return arr

def detect_faces_in_image(img_rgb, scaleFactor=1.1, minNeighbors=4):
    """
    Detect faces (x,y,w,h) in an RGB image using Haar cascade.
    Returns list of rectangles.
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, scaleFactor, minNeighbors)
    return faces

def extract_face_roi(img_rgb, rect, size=(200,200)):
    """Given RGB image and rect (x,y,w,h), return grayscale resized face ROI for recognizer."""
    x,y,w,h = rect
    face = img_rgb[y:y+h, x:x+w]
    gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    try:
        resized = cv2.resize(gray, size)
    except Exception:
        resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return resized

# ---------------------
# Sidebar navigation
# ---------------------
page = st.sidebar.selectbox('Choose section', ['Dashboard', 'Student Performance Predictor', 'Assignment Sentiment', 'Face Attendance (LBPH)', 'Exports & Runbook'])

# ---------------------
# Cached sample
# ---------------------
@st.cache_data
def sample_sentiment_dataset():
    data = {
        'text': [
            'Great work, well explained', 'Poor explanation, many errors', 'Excellent insights and nice layout',
            'Bad quality, not submitted on time', 'Loved the approach, very clear', 'Confusing and incomplete'
        ],
        'label': [1, 0, 1, 0, 1, 0]
    }
    return pd.DataFrame(data)

# ---------------------
# Dashboard
# ---------------------
if page == 'Dashboard':
    st.header('Class Dashboard')
    st.markdown('Upload a CSV with at least: student_id, name, attendance_percent, previous_marks, hours_studied, participation_score, final_grade (optional)')
    uploaded = st.file_uploader('Upload students CSV for dashboard (optional)', type=['csv'])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.subheader('Preview')
        st.dataframe(df.head(), width="stretch")

        col1, col2, col3 = st.columns(3)
        with col1:
            if 'final_grade' in df.columns:
                st.metric('Class avg grade', round(df['final_grade'].mean(), 2))
            else:
                st.metric('Students', len(df))
        with col2:
            if 'attendance_percent' in df.columns:
                st.metric('Avg attendance %', round(df['attendance_percent'].mean(), 2))
        with col3:
            if 'hours_studied' in df.columns:
                st.metric('Avg hours studied', round(df['hours_studied'].mean(), 2))

        st.subheader('Visualizations')
        viz_col1, viz_col2 = st.columns(2)
        if 'final_grade' in df.columns:
            fig = px.histogram(df, x='final_grade', nbins=10, title='Grade distribution')
            viz_col1.plotly_chart(fig, width="stretch")
        if 'attendance_percent' in df.columns:
            fig2 = px.box(df, y='attendance_percent', title='Attendance distribution')
            viz_col2.plotly_chart(fig2, width="stretch")

        st.subheader('At-risk students (simple rule)')
        risk_thresh = st.slider('Risk grade threshold', 40, 70, 50)
        if 'final_grade' in df.columns:
            at_risk = df[df['final_grade'] < risk_thresh]
            st.dataframe(at_risk, width="stretch")
            href = get_table_download_link(at_risk, 'at_risk.csv')
            st.markdown(f'[Download at-risk CSV]({href})')
        else:
            st.info('Upload final_grade column to identify at-risk by grades.')
    else:
        st.info('Upload students CSV to populate dashboard')

# ---------------------
# Student Performance Predictor
# ---------------------
if page == 'Student Performance Predictor':
    st.header('Student Performance Predictor')
    st.markdown('Upload a CSV of students with features: student_id (or name), attendance_percent, previous_marks, hours_studied, participation_score and optional final_grade to train a model.')

    st.markdown('**1) Upload training CSV (with final_grade)**')
    train_file = st.file_uploader('Training CSV', type=['csv'], key='traincsv')

    model = None
    if train_file:
        train_df = pd.read_csv(train_file)
        st.write('Training dataset preview:')
        st.dataframe(train_df.head(), width="stretch")

        required_cols = ['attendance_percent', 'previous_marks', 'hours_studied', 'participation_score', 'final_grade']
        if not all([c in train_df.columns for c in required_cols]):
            st.error(f'Missing required columns. Required: {required_cols}')
        else:
            risk_boundary = st.slider('Define failure threshold (grade < )', 30, 60, 40)
            train_df['at_risk'] = (train_df['final_grade'] < risk_boundary).astype(int)

            X = train_df[['attendance_percent', 'previous_marks', 'hours_studied', 'participation_score']]
            y = train_df['at_risk']

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            pipeline = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=100, random_state=42))
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            acc = accuracy_score(y_test, preds)
            st.success(f'Model trained — test accuracy: {acc:.2f}')
            model = pipeline

            try:
                imp = pipeline.named_steps['randomforestclassifier'].feature_importances_
                feat = X.columns
                fig = px.bar(x=feat, y=imp, title='Feature importances')
                st.plotly_chart(fig, width="stretch")
            except Exception:
                pass

    st.markdown('**2) Predict using a CSV of students (batch)**')
    predict_file = st.file_uploader('Students CSV for prediction (must contain attendance_percent, previous_marks, hours_studied, participation_score)', type=['csv'], key='predictcsv')
    if predict_file and model is None:
        st.warning('You uploaded prediction file but no trained model. You can still run a simple rule-based prediction.')

    if predict_file:
        pred_df = pd.read_csv(predict_file)
        st.write('Preview:')
        st.dataframe(pred_df.head(), width="stretch")
        req = ['attendance_percent', 'previous_marks', 'hours_studied', 'participation_score']
        if not all([c in pred_df.columns for c in req]):
            st.error(f'Prediction file missing columns. Required: {req}')
        else:
            Xnew = pred_df[req]
            if model:
                pred_prob = model.predict_proba(Xnew)[:, 1] if hasattr(model, 'predict_proba') else model.predict(Xnew)
                pred_label = (pred_prob >= 0.5).astype(int)
                pred_df['risk_probability'] = pred_prob
                pred_df['at_risk_pred'] = pred_label
            else:
                score = (0.4 * (100 - pred_df['attendance_percent']) +
                         0.4 * (100 - pred_df['previous_marks']) +
                         0.1 * (10 - pred_df['hours_studied']) * 10 +
                         0.1 * (10 - pred_df['participation_score']) * 10)
                prob = np.clip(score / 100, 0, 1)
                pred_df['risk_probability'] = prob
                pred_df['at_risk_pred'] = (prob > 0.5).astype(int)

            st.subheader('Predictions')
            st.dataframe(pred_df.head(), width="stretch")
            csv_link = get_table_download_link(pred_df, 'predictions.csv')
            st.markdown(f'[Download predictions CSV]({csv_link})')

    st.markdown('**3) Single student manual check (quick)**')
    st.write('Fill values for a single student and get a model prediction or rule-based estimate.')
    with st.form('single_student'):
        name = st.text_input('Student name / id')
        a = st.number_input('Attendance %', min_value=0.0, max_value=100.0, value=85.0)
        pm = st.number_input('Previous marks (0-100)', min_value=0.0, max_value=100.0, value=70.0)
        hrs = st.number_input('Hours studied per week', min_value=0.0, max_value=100.0, value=5.0)
        part = st.number_input('Participation score (0-10)', min_value=0.0, max_value=10.0, value=6.0)
        submitted = st.form_submit_button('Predict')
    if submitted:
        row = pd.DataFrame([[a, pm, hrs, part]], columns=['attendance_percent', 'previous_marks', 'hours_studied', 'participation_score'])
        if model:
            proba = model.predict_proba(row)[:, 1][0] if hasattr(model, 'predict_proba') else model.predict(row)[0]
            label = int(proba >= 0.5)
            st.write(f'Predicted risk probability: {proba:.2f} — At risk: {label}')
        else:
            score = (0.4 * (100 - a) + 0.4 * (100 - pm) + 0.1 * (10 - hrs) * 10 + 0.1 * (10 - part) * 10)
            prob = np.clip(score / 100, 0, 1)
            st.write(f'Rule-based risk probability: {prob:.2f} — At risk: {int(prob > 0.5)}')

# ---------------------
# Assignment Feedback Sentiment Analysis
# ---------------------
if page == 'Assignment Sentiment':
    st.header('Assignment Feedback — Sentiment Analysis')
    st.markdown('You can upload a CSV column with comments, or paste newline-separated comments.')
    col1, col2 = st.columns([2, 1])
    with col1:
        comments_file = st.file_uploader('Upload CSV with a column named "comment" or "feedback"', type=['csv'])
        comments_text = st.text_area('Or paste comments (one per line)')
    with col2:
        st.markdown('Settings')
        use_textblob = st.checkbox('Use TextBlob (if installed) for sentiment', value=TEXTBLOB_AVAILABLE and True)
        min_wordcloud = st.slider('Min words for wordcloud', 5, 50, 10)

    comments = None
    if comments_file:
        cdf = pd.read_csv(comments_file)
        col_candidates = [c for c in cdf.columns if c.lower() in ['comment', 'comments', 'feedback', 'text']]
        if col_candidates:
            comments = cdf[col_candidates[0]].astype(str).dropna().tolist()
        else:
            st.error('Could not find comment column (looked for comment/comments/feedback/text)')
    if comments_text and len(comments_text.strip()) > 0:
        clines = [l.strip() for l in comments_text.splitlines() if l.strip()]
        comments = clines

    if comments:
        st.write(f'Loaded {len(comments)} comments')
        if use_textblob and TEXTBLOB_AVAILABLE:
            labels = []
            probs = []
            for t in comments:
                tb = TextBlob(t)
                polarity = tb.sentiment.polarity
                probs.append((polarity + 1) / 2)
                labels.append('positive' if polarity > 0 else ('negative' if polarity < 0 else 'neutral'))
        else:
            pos_words = set(['good', 'great', 'excellent', 'well', 'nice', 'clear', 'love', 'liked', 'awesome', 'fantastic', 'superb'])
            neg_words = set(['bad', 'poor', 'confusing', 'incomplete', 'late', 'wrong', 'hate', 'terrible', 'awful', 'boring'])
            labels = []
            probs = []
            for t in comments:
                txt = t.lower()
                pcount = sum(w in txt for w in pos_words)
                ncount = sum(w in txt for w in neg_words)
                score = pcount - ncount
                if score > 0:
                    labels.append('positive')
                elif score < 0:
                    labels.append('negative')
                else:
                    labels.append('neutral')
                probs.append(1 / (1 + np.exp(-score)))

        result_df = pd.DataFrame({'comment': comments, 'sentiment': labels, 'score': probs})
        st.dataframe(result_df.head(200), width="stretch")

        st.subheader('Summary')
        st.write(result_df['sentiment'].value_counts())
        fig = px.pie(result_df, names='sentiment', title='Sentiment breakdown')
        st.plotly_chart(fig, width="stretch")

        st.subheader('Word Cloud (all comments)')
        all_text = ' '.join(comments)
        if len(all_text.split()) >= min_wordcloud:
            wc = WordCloud(width=800, height=400).generate(all_text)
            fig_wc = plt.figure(figsize=(10, 4))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            st.pyplot(fig_wc)
        else:
            st.info('Not enough words for word cloud')

        csv_link = get_table_download_link(result_df, 'sentiment_results.csv')
        st.markdown(f'[Download sentiment CSV]({csv_link})')

# ---------------------
# Face-based Attendance (LBPH)
# ---------------------
if page == 'Face Attendance (LBPH)':
    st.header('Face-based Attendance (LBPH recognizer)')
    st.markdown('Upload **registered student images** (one or more images per student). Filenames will be used to infer the student name (e.g., `rahul_1.jpg` → name `rahul`). Then upload a class photo (or use webcam) to detect & match faces.')

    if not LBPH_AVAILABLE:
        st.warning('LBPH recognizer not available. Install `opencv-contrib-python` to enable LBPH face matching. The app will still do detection-only.')
        st.info('Install with: pip install opencv-contrib-python')

    reg_files = st.file_uploader('Upload registered student images (multiple)', type=['jpg', 'jpeg', 'png'], accept_multiple_files=True, key='regimgs')
    train_button = st.button('Train recognizer on uploaded registered images')
    confidence_threshold = st.slider('Max confidence threshold (lower = stricter match). Typical good range: 40-90', 40, 200, 80)

    # Storage for training data
    labels_map = {}        # int -> name
    name_to_label = {}     # name -> int
    faces_training = []    # list of grayscale face images (numpy arrays)
    faces_labels = []      # list of ints

    if reg_files:
        st.write(f'Loaded {len(reg_files)} registered images (preview)')
        # Show small previews
        previews = []
        for f in reg_files[:12]:
            try:
                img = Image.open(f).convert('RGB')
                previews.append(img)
            except Exception:
                pass
        if previews:
            st.image(previews, width="stretch")

        # Prepare training data by detecting face in each registered image
        next_label = 0
        for f in reg_files:
            fname = os.path.splitext(f.name)[0]
            # heuristic: if file name contains underscore or dash, take part before underscore; else use full name
            base_name = fname.split('_')[0].split('-')[0]
            name = base_name.strip().lower()
            if name == '':
                name = fname.lower()

            # assign numeric label
            if name not in name_to_label:
                name_to_label[name] = next_label
                labels_map[next_label] = name
                next_label += 1

            label = name_to_label[name]

            try:
                pil = Image.open(f).convert('RGB')
                img_rgb = pil_to_cv2(pil)
                faces = detect_faces_in_image(img_rgb)
                if len(faces) == 0:
                    st.warning(f'No face detected in registered image: {f.name}. Skipping.')
                    continue
                # choose largest face
                largest = max(faces, key=lambda r: r[2]*r[3])
                face_roi = extract_face_roi(img_rgb, largest)
                faces_training.append(face_roi)
                faces_labels.append(label)
            except Exception as e:
                st.warning(f'Failed to process {f.name}: {e}')
                continue

        st.success(f'Prepared training samples for {len(name_to_label)} students and {len(faces_training)} total face images.')

    recognizer = None
    if train_button:
        if len(faces_training) == 0:
            st.error('No training faces found. Upload registered images with visible faces first.')
        else:
            if LBPH_AVAILABLE:
                try:
                    recognizer = cv2.face.LBPHFaceRecognizer_create()
                    recognizer.train(faces_training, np.array(faces_labels))
                    st.success('LBPH recognizer trained successfully.')
                    st.write(f'Registered students: {list(name_to_label.keys())}')
                except Exception as e:
                    st.error('Failed to train LBPH recognizer. See details in console.')
                    st.text(traceback.format_exc())
            else:
                st.error('LBPH unavailable. Install opencv-contrib-python and restart.')

    # Class photos for attendance
    class_photos = st.file_uploader('Upload class photo(s) to mark attendance (multiple)', type=['jpg', 'jpeg', 'png'], accept_multiple_files=True, key='classphotos')
    attendance_records = []

    if class_photos:
        # If recognizer hasn't been trained in current run but LBPH is available and training samples exist, train automatically
        if recognizer is None and LBPH_AVAILABLE and len(faces_training) > 0:
            try:
                recognizer = cv2.face.LBPHFaceRecognizer_create()
                recognizer.train(faces_training, np.array(faces_labels))
                st.info('Auto-trained recognizer from uploaded registered images.')
            except Exception:
                st.warning('Auto-training failed. You can click the Train recognizer button.')

        for f in class_photos:
            st.write('Processing', f.name)
            pil = Image.open(f).convert('RGB')
            img_rgb = pil_to_cv2(pil)
            faces = detect_faces_in_image(img_rgb)
            st.write(f'Detected {len(faces)} faces in {f.name}')
            img_draw = img_rgb.copy()

            matched_names = []
            # For each detected face, try to predict name if recognizer available
            for (x, y, w, h) in faces:
                roi_gray = extract_face_roi(img_rgb, (x, y, w, h))
                name = None
                conf = None
                if recognizer is not None and LBPH_AVAILABLE:
                    try:
                        # recognizer.predict expects grayscale image
                        label_pred, confidence = recognizer.predict(roi_gray)
                        conf = float(confidence)
                        # lower confidence is better
                        if conf <= confidence_threshold:
                            name = labels_map.get(label_pred, None)
                        else:
                            name = None
                    except Exception as e:
                        name = None
                # draw rectangle and label
                cv2.rectangle(img_draw, (x, y), (x + w, y + h), (0, 255, 0), 2)
                display_label = name if name is not None else 'Unknown'
                if conf is not None:
                    display_label = f'{display_label} ({conf:.1f})'
                # put text (use OpenCV to write)
                try:
                    cv2.putText(img_draw, display_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                except Exception:
                    pass
                if name:
                    matched_names.append(name)
            # show annotated image
            try:
                st.image(img_draw, width="stretch")
            except Exception:
                st.image(img_draw)
            st.write('Matched names:', matched_names if matched_names else 'None')
            attendance_records.append({'photo': f.name, 'matches': matched_names})

        if attendance_records:
            st.subheader('Attendance summary')
            st.write(attendance_records)
            attendance_df = pd.DataFrame([{'photo': r['photo'], 'matches': ",".join(r['matches'])} for r in attendance_records])
            st.dataframe(attendance_df, width="stretch")
            st.markdown(f'[Download attendance CSV]({get_table_download_link(attendance_df, "attendance.csv")})')

    # Live webcam recognition (optional)
    st.markdown('---')
    st.subheader('Live camera (LBPH) — optional demo')
    run_live = st.checkbox('Start live webcam recognition')
    if run_live:
        if not LBPH_AVAILABLE:
            st.error('LBPH unavailable on this environment. Install opencv-contrib-python to enable live recognition.')
        else:
            if recognizer is None:
                st.warning('Recognizer is not trained. Upload registered images and click Train recognizer first (or upload and click Train).')
            else:
                cap = cv2.VideoCapture(0)
                stframe = st.image([], width="stretch")
                st.info('Press Stop (uncheck) to end webcam.')
                try:
                    while run_live:
                        ret, frame = cap.read()
                        if not ret:
                            st.error('Unable to read from webcam.')
                            break
                        # frame is BGR
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        faces = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml').detectMultiScale(gray, 1.1, 4)
                        for (x, y, w, h) in faces:
                            roi_gray = gray[y:y+h, x:x+w]
                            try:
                                roi_resized = cv2.resize(roi_gray, (200, 200))
                                label_pred, confidence = recognizer.predict(roi_resized)
                                name = labels_map.get(label_pred, 'Unknown')
                                display_label = f'{name} ({confidence:.1f})' if confidence is not None else name
                                color = (0, 255, 0) if confidence <= confidence_threshold else (0, 0, 255)
                                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                                cv2.putText(frame, display_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                            except Exception:
                                pass
                        # convert BGR to RGB for display
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        stframe.image(frame_rgb, width="stretch")
                        # update run_live checkbox state
                        run_live = st.checkbox('Start live webcam recognition', value=True)
                except Exception as e:
                    st.error(f'Webcam error: {e}')
                finally:
                    cap.release()

# ---------------------
# Exports & Runbook
# ---------------------
if page == 'Exports & Runbook':
    st.header('Exports & Runbook')
    st.markdown('Instructions to run locally and required packages:')
    st.code('pip install streamlit pandas numpy scikit-learn matplotlib plotly wordcloud opencv-contrib-python pillow')
    st.markdown('Optional packages for sentiment & PDF:')
    st.code('pip install textblob fpdf')
    st.markdown('Run:')
    st.code('streamlit run smart_classroom_hub_updated.py')
    st.markdown('Notes:')
    st.markdown('- LBPH face matching requires `opencv-contrib-python`. Install it if you want LBPH matching (pip install opencv-contrib-python).')
    if FPDF_AVAILABLE:
        st.success('PDF export available via FPDF')
    else:
        st.info('PDF export disabled (install fpdf)')


# Footer
st.markdown('---')
st.caption('SmartClassroom Hub — Minimal demo app. Share feedback for enhancements!')
