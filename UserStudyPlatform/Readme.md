# Video Browsing Interactive Webpage

An interactive web platform designed for video browsing, preference collection, and thumbnail performance analysis.

---

## 🚀 Features

### 1. User Authentication
* Secure login system.
* User IDs and passwords are persisted in the database/localStorage.

### 2. User Dashboard
After logging in, users can choose between two main modules:
* **User Preference Collection**: Users browse a library of 100 videos, select their favorites, and provide ratings to build a profile.
* **Thumbnail Clicking and Video Viewing**: 
    * The backend recommends **10 videos** to the user.
    * Each video displays **6 different thumbnails** (pre-prepared using various algorithms).
    * Users click a thumbnail to watch the video.
    * After viewing, users complete an evaluation questionnaire before returning to the selection pool.

---

## 🛠 How to Run

You can run this project using any of the following methods:

### Method 1: VS Code Live Server
1. Install the **"Live Server"** extension in VS Code.
2. Right-click `index.html`.
3. Select **"Open with Live Server"**.

### Method 2: Python HTTP Server
Run the following command in your terminal:
```bash
python -m http.server 8000
```
Then, visit: `http://localhost:8000`

### Method 3: Node.js http-server
Run the following command:
```bash
npx http-server
```

## Data Management
All user data is stored in localStorage, keyed by user_id.

### Clearing Specific User Data
If you need to wipe data for a specific user (e.g., P001) without clearing the entire storage, run this script in your browser's Developer Console (F12):
```JavaScript
let p = JSON.parse(localStorage.getItem('preferences')); 
localStorage.setItem('preferences', JSON.stringify(p.filter(x => x.user_id !== 'P001')));
```