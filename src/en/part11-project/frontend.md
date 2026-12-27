<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~26 min read</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Intermediate</span>
</div>

# Frontend and Interaction

> Read the recommendation API in [11.4](./online-pipeline.md) first. This section shows how the frontend calls that API and feeds user behavior back into the system, closing the loop.

Lin types “s”, “sp” and “spy”. Which results belong on screen if the first request finishes last? A similar problem occurs when a recommendation response arrives just after sign-out.

After reading this chapter, you will be able to:

- List the frontend stack (Vue 3 / Tailwind / Pinia / Vue Router / Axios) and the five core page types
- Implement logged-in/guest access control with route `meta` + `beforeEach` guards
- Describe the design essentials of the three core components: MovieCard / MovieRow / StarRating
- Explain how the home page conditionally renders "For You" based on login state and auto-loads recommendations after login
- Manage authentication state centrally with Pinia and control search request frequency with debounce
- Explain how the signup page's preferred genres drive the cold start strategy
- Work through 4 tiered practice problems

---

## 11.5.0 Frontend Overview

This project's frontend stack:

| Technology | Purpose |
|------|------|
| Vue.js 3 | Progressive JS framework, uses the Composition API |
| Tailwind CSS | CSS framework, utility classes for fast styling |
| Pinia | State management library, manages auth state |
| Vue Router | Routing, handles page navigation |
| Axios | HTTP client, talks to the backend API |

Core pages: Home (personalized recommendations / trending / categories), Movie Detail (info + rating), Auth (login/signup), Profile (history / preferences), and Search (global real-time search).

![The five frontend pages and their roles: presentation + behavior collection, forming a data loop](../images/part11-frontend-pages.svg)

> Check three things as you read. Login needs a profile, the home page must show only the current user’s films, and search should accept only the latest query’s response.

---

## 11.5.1 Project Structure and Routing

Directory layout: `components/` (reusable), `views/` (page-level), `services/` (API), `stores/` (state).

```javascript
const routes = [
  { path: '/', name: 'Home', component: Home },
  { path: '/movie/:id', name: 'MovieDetail', component: MovieDetail, props: true },
  { path: '/search', name: 'Search', component: Search },
  { path: '/auth', name: 'Auth', component: Auth, meta: { guest: true } },
  { path: '/profile', name: 'Profile', component: Profile, meta: { requiresAuth: true } },
]
```

`meta` flags access requirements, and the navigation guard `beforeEach` checks them before each transition:

```javascript
router.beforeEach((to) => {
  const auth = useAuthStore()
  if (to.meta.requiresAuth && !auth.isAuthenticated) return '/auth'
  if (to.meta.guest && auth.isAuthenticated) return '/'
})
```

Install Pinia and await `useAuthStore().restore()` before installing the router. This avoids redirecting users while their profiles are loading after a refresh. The guard chooses a page. The server authenticates each request independently.

---

## 11.5.2 Core Component Design

**MovieCard**: the most basic unit. It takes `movie` and `width` and displays the poster/title/year/rating. Design essentials: the whole card is a clickable `<router-link>`; images lazy-load with `loading="lazy"`; `@error` listens for load failures and shows a placeholder; `group-hover` reveals details on hover.

**MovieRow**: organizes cards into a horizontally scrollable row (Netflix-style). A `ref` points at the DOM scroll container, and arrows appear dynamically based on scroll position:

```javascript
import { ref } from 'vue'
const scrollContainer = ref(null)
const showLeftArrow = ref(false)
const showRightArrow = ref(true)
const updateArrows = () => {
  const { scrollLeft, scrollWidth, clientWidth } = scrollContainer.value
  showLeftArrow.value = scrollLeft > 0
  showRightArrow.value = scrollLeft < scrollWidth - clientWidth - 10   // ← KEY LINE: control arrows based on scroll position
}
```

**StarRating.** The UI uses 1–10. Three stars become 6 on import and five become 10. A 4 entered here already uses the ten-point scale. Zero represents no choice in the component. Validate the range before saving. Hovering previews a score without overwriting the stored rating.

```javascript
const hoverRating = ref(0)
const userRating = ref(0)
const getStarClass = (star) => {
  const currentRating = hoverRating.value || userRating.value          // ← KEY LINE: hover takes precedence over the saved score
  return star <= currentRating ? 'text-yellow-400' : 'text-gray-600'
}
```

---

## 11.5.3 Home Page

A user may already be signed in when Home mounts. Ask the [Vue watcher](https://vuejs.org/guide/essentials/watchers.html) to check the user ID immediately. Invalidate the old request on sign-out, account change or unmount so it cannot update the new page.

```javascript
import { ref, watch } from 'vue'
import { useAuthStore } from '../stores/auth'
import { movieApi } from '../services/api'

const auth = useAuthStore()
const forYouMovies = ref([])
const loadingForYou = ref(false)
const forYouError = ref(false)

watch(() => auth.isAuthenticated ? auth.user.user_id : null,
  async (id, previous, onCleanup) => {
    let current = true
    onCleanup(() => { current = false })
    forYouMovies.value = []
    forYouError.value = false
    loadingForYou.value = id != null
    if (id == null) return
    try {
      const films = await movieApi.getRecommendations()
      if (current) forYouMovies.value = films
    } catch (error) {
      if (current) forYouError.value = true
    } finally {
      if (current) loadingForYou.value = false
    }
  }, { immediate: true })
```

Show “For You” after sign-in. An empty array can fall back to popular films. If `forYouError` is true, show a temporary failure and offer a retry. An empty result and a failed request need different messages.

---

## 11.5.4 Movie Detail Page

For `/movie/123`, read `route.params.id`. This excerpt assumes the API module also supplies `getMovie` and `getMovieCast`. Movie details remain usable if the cast request fails.

```javascript
import { ref } from 'vue'
import { useRoute } from 'vue-router'
import { movieApi } from '../services/api'
const movie = ref(null)
const cast = ref([])
const route = useRoute()
const fetchMovieDetails = async () => {
  const movieId = route.params.id                                  // ← KEY LINE: get the movie ID from the route
  const movieResponse = await movieApi.getMovie(movieId)
  movie.value = movieResponse.data
  cast.value = []
  try {
    const castResponse = await movieApi.getMovieCast(movieId)
    cast.value = castResponse.data.cast
  } catch (error) {
    // Silent handling: missing cast data doesn't affect display
  }
}
const handleRated = (rating) => {
  fetchMovieDetails()                          // ← KEY LINE: refresh after rating to update the average score
}
```

After a successful rating, refresh the details and append the event in chronological order. UCB settles an impression only once its observation window closes.

![The data loop: frontend rating/view/search → backend → feature update → the next request](../images/part11-data-loop.svg)

---

## 11.5.5 API Integration and State Management

**Send just the two limits.** The server obtains identity from authentication. These are the relevant calls in the API module. Set `VITE_API_URL` for a separate development server or route `/api` through a same-origin reverse proxy.

```javascript
import axios from 'axios'

const origin = import.meta.env.VITE_API_URL || ''
export const api = axios.create({ baseURL: origin + '/api', timeout: 10000 })

export const movieApi = {
  async getRecommendations(topK = 20, recallTopK = 100) {
    const { data } = await api.post('/recommendations/recommend',
      { top_k: topK, recall_top_k: recallTopK })
    if (!Array.isArray(data.recommendations)) throw new Error('Invalid response')
    return data.recommendations
  },
}
```

With the example response from [11.4](./online-pipeline.md), the first title from `getRecommendations(1, 100)` should be `Orbit`. An empty array is valid.

**Login has two steps.** In this Pinia example a same-origin session restores a short-lived token. Assume `/auth/session` and `/auth/login` return `access_token` and `/auth/me` returns a profile with `user_id`. Adapt these calls to the actual backend. Keep the token in memory and request a fresh one on refresh.

```javascript
import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { api } from '../services/api'

export const useAuthStore = defineStore('auth', () => {
  const token = ref(null)
  const user = ref(null)
  const isAuthenticated = computed(() => !!token.value && !!user.value)
  let attempt = 0

  function clear() {
    user.value = token.value = null
    delete api.defaults.headers.common.Authorization
  }

  async function identify(path, body) {
    const mine = ++attempt
    clear()
    try {
      const { data } = await api.post(path, body)
      if (mine !== attempt || !data.access_token) return false
      token.value = data.access_token
      api.defaults.headers.common.Authorization = 'Bearer ' + token.value
      const profile = await api.get('/auth/me')
      if (mine !== attempt) return false
      if (profile.data?.user_id == null) throw new Error('Missing user ID')
      user.value = profile.data
      return true
    } catch (error) {
      if (mine === attempt) clear()
      return false
    }
  }

  const login = (email, password) => identify('/auth/login', { email, password })
  const restore = () => identify('/auth/session')
  async function logout() {
    attempt++
    clear()
    await api.post('/auth/logout')
  }
  return { user, isAuthenticated, login, restore, logout }
})
```

When the token arrives, `user` is still empty. Only a valid profile makes `isAuthenticated` true. Sign-out clears local state immediately, then ends the server session. Prompt for a retry if the server-side logout fails.

---

## 11.5.6 Search Implementation

Wait 300 ms after the last input. Debouncing can cancel a pending timer, but a request already sent may still arrive late. The cleanup callback cancels the timer and invalidates previous results. Here `searchApi.searchMovies` returns an array of films.

```javascript
import { ref, watch } from 'vue'
import { searchApi } from '../services/api'

const searchQuery = ref('')
const searchResults = ref([])
const isSearching = ref(false)
const searchError = ref(false)
watch(searchQuery, (input, previous, onCleanup) => {
  const query = input.trim()
  searchResults.value = []
  searchError.value = false
  isSearching.value = !!query
  if (!query) return
  let current = true
  const timer = setTimeout(async () => {
    try {
      const films = await searchApi.searchMovies(query)
      if (current) searchResults.value = films
    } catch (error) {
      if (current) searchError.value = true
    } finally {
      if (current) isSearching.value = false
    }
  }, 300)
  onCleanup(() => {
    current = false
    clearTimeout(timer)
  })
})
```

Imagine that “s” and then “spy” each trigger a search, and “spy” finishes first. The earlier callback has `current` set to false, so the late response cannot replace the list. Clearing the box also resets the list and loading state.

---

## 11.5.7 Authentication and Cold Start

The auth page hosts both login and signup forms, toggled by `isSignup`. The signup form includes a "preferred genres" field — relevant to cold start: new users have no history, so the system recommends by preferred genres first. Use `reactive` for the multi-field form:

```javascript
import { reactive, ref } from 'vue'
const isSignup = ref(false)
const signupForm = reactive({
  email: '', password: '', gender: '', age: '',
  preferred_genres: [],                                // ← KEY LINE: preferred genre list, drives cold start
})
const toggleGenre = (genreName) => {
  const index = signupForm.preferred_genres.indexOf(genreName)
  if (index === -1) signupForm.preferred_genres.push(genreName)
  else signupForm.preferred_genres.splice(index, 1)
}
```

The preferred genres chosen at signup are stored in the database for the online cold start module's `PreferredGenreStrategy` (see [11.4](./online-pipeline.md)).

> When debugging, check the identity, request body and response array before looking at rendering. Delay the first response and confirm it cannot overwrite newer results.

---

## Common mistakes in 11.5

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Passing login state via props | Each page receives user separately | Tedious, error-prone, out of sync | Centralize with Pinia |
| 2 | Search without debounce | Request per keystroke | Floods the API, jank | 300ms debounce |
| 3 | Rely only on route guards | The API omits identity checks | Navigation does not establish identity | Authenticate at the server |
| 4 | Preferred genres not persisted | Lost right after signup | No cold start personalization | Store for PreferredGenreStrategy |
| 5 | No refresh after rating | Average score doesn't update | Users get confused | handleRated refetches details |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Stack | Vue3/Tailwind/Pinia/Router/Axios | Lightweight, industry-flavored frontend |
| Route guards | meta + beforeEach | Centralized access, decoupled pages |
| Core components | Card/Row/StarRating | Reusable, reactive |
| Conditional rendering | For You only when logged in | Personalized vs guest |
| Pinia | Session restoration and reactive state | Share sign-in status across components |
| Debounce | Request only 300ms after typing stops | Controls search request rate |
| Data loop | Ratings/views/searches written back | Measure the effect on later recommendations |

### Common questions

**Q1: Why Pinia instead of passing login state via props?**
> A: Login state spans many components (home, detail, navbar); threading props through the tree is tedious and easily desynchronized. Pinia's single store + computed properties let any component call `useAuthStore()` and get automatic reactivity.

**Q2: Does a 300ms debounce feel slow to users?**
> It can. If the request takes 200 ms, results arrive about 500 ms after typing stops. Tune the delay against typing speed, request cost and acceptable wait time.

**Q3: How does the frontend influence recommendations?**
> A saved rating updates the history. The next request can read the new movie ID. Settle the impression reward separately at the end of its observation window.

### Connections to Later Chapters

- [11.4](./online-pipeline.md) defines the endpoint `POST /api/recommendations/recommend` used by `movieApi.getRecommendations`.
- `PreferredGenreStrategy` in **11.4** consumes the `preferred_genres` stored at signup in this section.
- **11.1**'s technology choices land here as the frontend stack.
- **11.6** deploys the frontend in containers (Nginx multi-stage build).

---

## Practice Problems

**Problem 11.5.1 — Route Guard** 🟢 Easy

What happens when a signed-in user with a restored profile visits `/auth`? What if a guest visits `/profile`?

<details>
<summary>Show solution</summary>

**Answer**　The first matches the `guest` check and is redirected to `/`. The second matches `requiresAuth` and is redirected to `/auth`.

**Key points:**
- meta flags permissions; the guard adjudicates uniformly.
- Logged-in users skip the login page; unauthenticated users authenticate first.

</details>

---

**Problem 11.5.2 — Debounce Behavior** 🟢 Easy

The input emits “s”, “sp”, then “spy” at 50 ms intervals. Wait one second after the last update. With 300 ms debouncing, how many requests fire? What if the interval is 400 ms?

<details>
<summary>Show solution</summary>

**Answer**　At 50 ms only the last request fires. At 400 ms all three fire, but only the most recent query’s results may remain on screen.

**Key points:**
- Debounce fires only after typing stops.
- The more continuous the typing, the fewer the requests.

</details>

---

**Problem 11.5.3 — Pinia Reactivity** 🟡 Medium

Starting signed out, the user gets a token and later a profile. When does Home fetch recommendations? What about a returning user on refresh?

<details>
<summary>Show solution</summary>

**Answer**　A token alone leaves `user` empty. Loading begins when the profile supplies the user ID. If the profile is already restored at mount, `immediate: true` checks the current state right away.

</details>

---

**🏆 Challenge: Complete the Data Loop** 🔴 Hard

A user gives a film 4 out of 10 on the detail page. Trace the effect on the next request and the later UCB settlement.

<details>
<summary>Hint</summary>

StarRating submits 4. The backend stores it and appends the movie ID to the right of `user:{id}:history`. The next request uses regular retrieval from five events onward. If 4 was the final rating in that impression’s window, settlement adds one trial and 0.4 reward to its genre.

</details>
