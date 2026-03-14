// Auth utilities using localStorage
const Auth = {
  getUsers() {
    return JSON.parse(localStorage.getItem('users') || '[]');
  },

  register(username, password) {
    const users = this.getUsers();
    if (users.find(u => u.username === username)) {
      return { success: false, message: 'Username already exists' };
    }
    users.push({ username, password });
    localStorage.setItem('users', JSON.stringify(users));
    return { success: true, message: 'Registration successful' };
  },

  login(username, password) {
    const users = this.getUsers();
    const user = users.find(u => u.username === username && u.password === password);
    if (user) {
      sessionStorage.setItem('currentUser', username);
      return { success: true };
    }
    return { success: false, message: 'Invalid username or password' };
  },

  getCurrentUser() {
    return sessionStorage.getItem('currentUser');
  },

  logout() {
    sessionStorage.removeItem('currentUser');
    window.location.href = 'index.html';
  },

  requireAuth() {
    if (!this.getCurrentUser()) {
      window.location.href = 'index.html';
      return false;
    }
    return true;
  }
};
